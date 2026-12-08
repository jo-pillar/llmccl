use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

use anyhow::{anyhow, Result};

use crate::config::SimConfig;
use crate::schedule::{build_flows, SketchTransmissionSource, TranslatedSchedule};
use crate::sketch::{
    sketch_to_allgather_symmetry_schedule, sketches_to_translated_schedule, SketchGraph,
};
use crate::topology::{QuotientLinkSpec, SymmetryQuotient, Topology};

use super::{
    BottleneckProfile, BottleneckProfileData, LinkPathKind, Percentage, ProfiledSketchTransmission,
    SimulationOptions, SimulationResult, RDMA_ACK_BYTES_ON_WIRE, RDMA_DATA_HEADER_BYTES_ON_WIRE,
    RDMA_PACKET_PAYLOAD_BYTES, SIMAI_ENDPOINT_EVENT_DELAY_NS, SIMAI_RDMA_APP_START_DELAY_NS,
};

const ORIGIN_SLICE_SIZE_BYTES: u64 = 1 << 19;

#[derive(Debug, Clone)]
struct SketchTransmissionTiming {
    source: SketchTransmissionSource,
    propagation_delay_ns: u64,
    transmission_time_ns: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct LinkRuntime {
    bandwidth_bps: u64,
    latency_ns: u64,
    load_multiplicity: usize,
    busy_until_ns: u64,
    active: bool,
    path_kind: LinkPathKind,
    data_queue: BinaryHeap<PrioritizedData>,
    next_data_seq: u64,
    ack_queue: VecDeque<QueuedPacket>,
    transmissions: usize,
    busy_ns: u64,
    queue_wait_ns: u64,
    last_finish_ns: u64,
}

#[derive(Debug, Clone)]
struct FlowRoutes {
    forward: Vec<usize>,
    ack: Vec<usize>,
    cross_host: bool,
    remaining_after_hop_ns: Vec<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PacketKind {
    Data,
    Ack,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Packet {
    flow_id: usize,
    kind: PacketKind,
    hop_index: usize,
    data_bytes: u64,
    slice_index: u64,
    slice_count: u64,
    epoch: u64,
    remaining_path_ns: u64,
    batch_span_ns: u64,
}

impl Packet {
    fn is_last_slice(self) -> bool {
        self.slice_index + 1 == self.slice_count
    }

    fn ack(flow_id: usize) -> Self {
        Self {
            flow_id,
            kind: PacketKind::Ack,
            hop_index: 0,
            data_bytes: 0,
            slice_index: 0,
            slice_count: 1,
            epoch: 0,
            remaining_path_ns: 0,
            batch_span_ns: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct QueuedPacket {
    packet: Packet,
    arrival_ns: u64,
}

#[derive(Debug, Clone, Copy)]
struct PrioritizedData {
    queued: QueuedPacket,
    enqueue_seq: u64,
}

impl Ord for PrioritizedData {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .queued
            .packet
            .epoch
            .cmp(&self.queued.packet.epoch)
            .then_with(|| {
                self.queued
                    .packet
                    .remaining_path_ns
                    .cmp(&other.queued.packet.remaining_path_ns)
            })
            .then_with(|| other.queued.arrival_ns.cmp(&self.queued.arrival_ns))
            .then_with(|| {
                other
                    .queued
                    .packet
                    .slice_index
                    .cmp(&self.queued.packet.slice_index)
            })
            .then_with(|| other.enqueue_seq.cmp(&self.enqueue_seq))
    }
}

impl PartialOrd for PrioritizedData {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for PrioritizedData {
    fn eq(&self, other: &Self) -> bool {
        self.enqueue_seq == other.enqueue_seq
    }
}

impl Eq for PrioritizedData {}

#[derive(Debug, Clone, Default)]
struct FlowTiming {
    start_ns: Option<u64>,
    send_complete_ns: Option<u64>,
    recv_complete_ns: Option<u64>,
    queue_wait_ns: u64,
    route_busy_ns: u64,
    route_latency_ns: u64,
    parent_release_ns: u64,
}

#[derive(Debug, Clone, Copy)]
enum EventKind {
    StartFlow { flow_id: usize },
    LinkArrive { link_id: usize, packet: Packet },
    LinkReady { link_id: usize },
    FlowSendComplete { flow_id: usize },
    FlowRecvComplete { flow_id: usize },
}

#[derive(Debug, Clone, Copy)]
struct Event {
    time_ns: u64,
    seq: u64,
    kind: EventKind,
}

impl EventKind {
    fn priority(self) -> u8 {
        // Tie-breaker for same timestamp: lower value is processed first.
        match self {
            EventKind::LinkReady { .. } => 1,
            _ => 0,
        }
    }
}

impl Ord for Event {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .time_ns
            .cmp(&self.time_ns)
            .then_with(|| other.kind.priority().cmp(&self.kind.priority()))
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for Event {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Event {
    fn eq(&self, other: &Self) -> bool {
        self.time_ns == other.time_ns && self.seq == other.seq
    }
}

impl Eq for Event {}

struct SymmetryMetadata {
    send_multiplicities: Vec<usize>,
}

pub(super) fn simulate_case(
    config: &SimConfig,
    schedule: &TranslatedSchedule,
    options: SimulationOptions,
) -> Result<SimulationResult> {
    let topology = Topology::from_config(config)?;
    simulate_schedule(
        config,
        schedule,
        topology,
        None,
        schedule.sends.len(),
        None,
        options,
    )
}

pub(super) fn simulate_sketch_case(
    config: &SimConfig,
    sketch: &SketchGraph,
    options: SimulationOptions,
) -> Result<SimulationResult> {
    if config.coll_name != "allgather" {
        return simulate_sketch_case_expanded(config, sketch, options);
    }

    let topology = Topology::from_config(config)?;
    let quotient = topology.allgather_root_symmetry_quotient()?;
    let plan =
        sketch_to_allgather_symmetry_schedule(sketch, config, &quotient.representative_roots)?;
    simulate_schedule(
        config,
        &plan.schedule,
        topology,
        Some(quotient),
        plan.logical_flow_count,
        Some(SymmetryMetadata {
            send_multiplicities: plan.send_multiplicities,
        }),
        options,
    )
}

pub(super) fn simulate_sketch_case_expanded(
    config: &SimConfig,
    sketch: &SketchGraph,
    options: SimulationOptions,
) -> Result<SimulationResult> {
    let schedule = sketches_to_translated_schedule(std::slice::from_ref(sketch), config)?;
    simulate_case(config, &schedule, options)
}

fn simulate_schedule(
    config: &SimConfig,
    schedule: &TranslatedSchedule,
    topo: Topology,
    quotient: Option<SymmetryQuotient>,
    logical_flow_count: usize,
    symmetry: Option<SymmetryMetadata>,
    options: SimulationOptions,
) -> Result<SimulationResult> {
    // Event-driven flow-level simulation of the translated schedule.
    if schedule.ngpus != config.hosts.host_num * config.hosts.gpus_per_host {
        return Err(anyhow!(
            "translated ngpus {} does not match config GPUs {}",
            schedule.ngpus,
            config.hosts.host_num * config.hosts.gpus_per_host
        ));
    }
    if let Some(metadata) = &symmetry {
        if metadata.send_multiplicities.len() != schedule.sends.len() {
            return Err(anyhow!(
                "symmetry metadata has {} multiplicities for {} sends",
                metadata.send_multiplicities.len(),
                schedule.sends.len()
            ));
        }
    }
    let flow_size = schedule.chunk_size_byte.unwrap_or(config.coll_bytes);
    let graph = build_flows(schedule, flow_size)?;
    let flow_multiplicities = graph
        .flows
        .iter()
        .map(|flow| {
            symmetry
                .as_ref()
                .and_then(|metadata| metadata.send_multiplicities.get(flow.order))
                .copied()
                .unwrap_or(1)
        })
        .collect::<Vec<_>>();
    if flow_multiplicities.contains(&0) {
        return Err(anyhow!("flow symmetry multiplicity must be positive"));
    }

    let (link_specs, physical_link_to_simulated) = match quotient {
        Some(quotient) => (quotient.links, quotient.physical_link_to_orbit),
        None => {
            let link_specs = topo
                .link_specs()
                .into_iter()
                .map(
                    |(_, bandwidth_bps, latency_ns, path_kind)| QuotientLinkSpec {
                        bandwidth_bps,
                        latency_ns,
                        path_kind,
                        load_multiplicity: 1,
                    },
                )
                .collect::<Vec<_>>();
            let identity = (0..link_specs.len()).collect::<Vec<_>>();
            (link_specs, identity)
        }
    };
    let mut links = link_specs
        .into_iter()
        .map(|spec| {
            make_link_runtime(
                spec.bandwidth_bps,
                spec.latency_ns,
                spec.path_kind,
                spec.load_multiplicity,
            )
        })
        .collect::<Vec<_>>();

    // Precompute forward and ACK link sequences for each flow.
    let mut route_cache = Vec::with_capacity(graph.flows.len());
    for flow in &graph.flows {
        let forward = topo
            .route_link_ids(flow.src, flow.dst)?
            .into_iter()
            .map(|link_id| physical_link_to_simulated[link_id])
            .collect::<Vec<_>>();
        let ack = if options.ack {
            topo.route_link_ids(flow.dst, flow.src)?
                .into_iter()
                .map(|link_id| physical_link_to_simulated[link_id])
                .collect()
        } else {
            Vec::new()
        };
        route_cache.push(FlowRoutes {
            remaining_after_hop_ns: remaining_path_after_each_hop(
                &forward,
                &links,
                flow.size_bytes
                    .saturating_add(RDMA_DATA_HEADER_BYTES_ON_WIRE),
            ),
            forward,
            ack,
            cross_host: flow.src / config.hosts.gpus_per_host
                != flow.dst / config.hosts.gpus_per_host,
        });
    }
    include_collective_descendants_in_remaining_paths(&graph.flows, &links, &mut route_cache);

    let mut remaining_parents: Vec<usize> = graph
        .flows
        .iter()
        .map(|flow| flow.recv_parents.len() + flow.send_parents.len())
        .collect();
    let mut parent_max_finish = vec![0_u64; graph.flows.len()];
    let mut finish_times = vec![0_u64; graph.flows.len()];
    let mut flow_timings = vec![FlowTiming::default(); graph.flows.len()];
    let mut events = BinaryHeap::new();
    let mut next_event_seq = 0_u64;
    for flow in &graph.flows {
        if remaining_parents[flow.id] == 0 {
            push_event(
                &mut events,
                &mut next_event_seq,
                SIMAI_ENDPOINT_EVENT_DELAY_NS,
                EventKind::StartFlow { flow_id: flow.id },
            );
        }
    }

    // BinaryHeap uses reversed ordering so the earliest event is popped first.
    let mut completed = 0_usize;
    while let Some(event) = events.pop() {
        match event.kind {
            EventKind::StartFlow { flow_id } => {
                flow_timings[flow_id].start_ns = Some(event.time_ns);
                let route = &route_cache[flow_id].forward;
                if route.is_empty() {
                    // Local transfer: no network hops, complete immediately.
                    push_event(
                        &mut events,
                        &mut next_event_seq,
                        event.time_ns,
                        EventKind::FlowSendComplete { flow_id },
                    );
                    push_event(
                        &mut events,
                        &mut next_event_seq,
                        event.time_ns,
                        EventKind::FlowRecvComplete { flow_id },
                    );
                    continue;
                }
                let flow = &graph.flows[flow_id];
                let slice_count = if route_cache[flow_id].cross_host {
                    flow.size_bytes.div_ceil(ORIGIN_SLICE_SIZE_BYTES).max(1)
                } else {
                    1
                };
                for slice_index in 0..slice_count {
                    let payload_bytes = if route_cache[flow_id].cross_host {
                        flow.size_bytes
                            .saturating_sub(slice_index * ORIGIN_SLICE_SIZE_BYTES)
                            .min(ORIGIN_SLICE_SIZE_BYTES)
                    } else {
                        flow.size_bytes
                    };
                    push_event(
                        &mut events,
                        &mut next_event_seq,
                        event.time_ns + SIMAI_RDMA_APP_START_DELAY_NS,
                        EventKind::LinkArrive {
                            link_id: route[0],
                            packet: Packet {
                                flow_id,
                                kind: PacketKind::Data,
                                hop_index: 0,
                                data_bytes: payload_bytes
                                    .saturating_add(RDMA_DATA_HEADER_BYTES_ON_WIRE),
                                slice_index,
                                slice_count,
                                epoch: flow.epoch,
                                remaining_path_ns: route_cache[flow_id].remaining_after_hop_ns[0],
                                batch_span_ns: 0,
                            },
                        },
                    );
                }
            }
            EventKind::LinkArrive { link_id, packet } => {
                let link = &mut links[link_id];
                let queued = QueuedPacket {
                    packet,
                    arrival_ns: event.time_ns,
                };
                match packet.kind {
                    PacketKind::Data => enqueue_data(link, queued),
                    // ACKs use a separate queue and are prioritized on RR links.
                    PacketKind::Ack => link.ack_queue.push_back(queued),
                }
                if !link.active && link.busy_until_ns <= event.time_ns {
                    push_event(
                        &mut events,
                        &mut next_event_seq,
                        event.time_ns,
                        EventKind::LinkReady { link_id },
                    );
                }
            }
            EventKind::LinkReady { link_id } => {
                try_start_link(
                    link_id,
                    event.time_ns,
                    &mut links,
                    &flow_multiplicities,
                    &route_cache,
                    &mut flow_timings,
                    &mut events,
                    &mut next_event_seq,
                );
            }
            EventKind::FlowSendComplete { flow_id } => {
                flow_timings[flow_id].send_complete_ns = Some(
                    flow_timings[flow_id]
                        .send_complete_ns
                        .unwrap_or(event.time_ns),
                );
                // Release children waiting on send-side dependencies.
                for child in &graph.flows[flow_id].children {
                    let child_flow = &graph.flows[*child];
                    if child_flow.send_parents.binary_search(&flow_id).is_ok() {
                        release_parent(
                            *child,
                            event.time_ns,
                            &mut parent_max_finish,
                            &mut remaining_parents,
                            &mut flow_timings,
                            &mut events,
                            &mut next_event_seq,
                        );
                    }
                }
            }
            EventKind::FlowRecvComplete { flow_id } => {
                if finish_times[flow_id] != 0 {
                    continue;
                }
                finish_times[flow_id] = event.time_ns;
                flow_timings[flow_id].recv_complete_ns = Some(event.time_ns);
                completed += 1;
                // Release children waiting on receive-side dependencies.
                for child in &graph.flows[flow_id].children {
                    let child_flow = &graph.flows[*child];
                    if child_flow.recv_parents.binary_search(&flow_id).is_ok() {
                        release_parent(
                            *child,
                            event.time_ns,
                            &mut parent_max_finish,
                            &mut remaining_parents,
                            &mut flow_timings,
                            &mut events,
                            &mut next_event_seq,
                        );
                    }
                }
            }
        }
    }

    if completed != graph.flows.len() {
        return Err(anyhow!(
            "flow dependency graph did not complete: {}/{} completed",
            completed,
            graph.flows.len()
        ));
    }

    let finish_time_ns = finish_times.iter().copied().max().unwrap_or(0);
    let critical_flow_id = finish_times
        .iter()
        .enumerate()
        .max_by_key(|(_, finish)| **finish)
        .map(|(id, _)| id);
    let bottleneck_profile = build_bottleneck_profile(
        &graph.flows,
        &flow_timings,
        critical_flow_id,
        finish_time_ns,
    )?;

    Ok(SimulationResult {
        time_us: finish_time_ns as f64 / 1000.0,
        bottleneck_profile,
        logical_flow_count,
        simulated_flow_count: graph.flows.len(),
    })
}

fn build_bottleneck_profile(
    flows: &[crate::schedule::Flow],
    timings: &[FlowTiming],
    critical_flow_id: Option<usize>,
    collective_finish_ns: u64,
) -> Result<Vec<BottleneckProfile>> {
    let Some(critical_flow_id) = critical_flow_id else {
        return Ok(Vec::new());
    };
    let original_transmissions = collect_original_sketch_transmissions(flows)?;
    let mut transmission_timings = Vec::<SketchTransmissionTiming>::new();
    let mut position_by_transmission = HashMap::<usize, usize>::new();

    for flow_id in critical_flow_chain_ids(flows, timings, critical_flow_id) {
        let Some(fragment) = flows[flow_id].sketch_source.as_ref() else {
            continue;
        };
        let source = original_transmissions
            .get(&fragment.transmission_index)
            .cloned()
            .unwrap_or_else(|| fragment.clone());
        let timing = &timings[flow_id];
        let position = match position_by_transmission.get(&source.transmission_index) {
            Some(position) => *position,
            None => {
                let position = transmission_timings.len();
                position_by_transmission.insert(source.transmission_index, position);
                transmission_timings.push(SketchTransmissionTiming {
                    source,
                    propagation_delay_ns: 0,
                    transmission_time_ns: 0,
                });
                position
            }
        };
        let aggregate = &mut transmission_timings[position];
        aggregate.propagation_delay_ns = aggregate
            .propagation_delay_ns
            .saturating_add(timing.route_latency_ns)
            .saturating_add(fixed_scheduling_delay_ns());
        aggregate.transmission_time_ns = aggregate
            .transmission_time_ns
            .saturating_add(timing.route_busy_ns)
            .saturating_add(timing.queue_wait_ns);
    }
    transmission_timings.sort_by_key(|timing| timing.source.transmission_index);

    Ok(transmission_timings
        .into_iter()
        .map(|timing| {
            let transmission_total_ns = timing
                .propagation_delay_ns
                .saturating_add(timing.transmission_time_ns);
            let (propagation_delay_percentage, transmission_time_percentage) =
                complementary_percentages(timing.propagation_delay_ns, transmission_total_ns);
            BottleneckProfile {
                sketch_transmission: ProfiledSketchTransmission {
                    transmission_index: timing.source.transmission_index,
                    sketch: format_sketch_transmission(&timing.source),
                    profile_data: BottleneckProfileData {
                        propagation_delay_portion: propagation_delay_percentage,
                        transmission_time_portion: transmission_time_percentage,
                        total_time_share: Percentage::from_ratio(
                            transmission_total_ns,
                            collective_finish_ns,
                        ),
                    },
                },
            }
        })
        .collect())
}

fn critical_flow_chain_ids(
    flows: &[crate::schedule::Flow],
    timings: &[FlowTiming],
    critical_flow_id: usize,
) -> Vec<usize> {
    let mut flow_ids = Vec::new();
    let mut seen = HashSet::new();
    let mut current = Some(critical_flow_id);
    while let Some(flow_id) = current {
        if !seen.insert(flow_id) {
            break;
        }
        flow_ids.push(flow_id);
        current = previous_bottleneck_flow(flows, timings, flow_id).map(|parent| parent.flow_id);
    }
    flow_ids.reverse();
    flow_ids
}

fn collect_original_sketch_transmissions(
    flows: &[crate::schedule::Flow],
) -> Result<HashMap<usize, SketchTransmissionSource>> {
    let mut transmissions = HashMap::<usize, SketchTransmissionSource>::new();
    for fragment in flows.iter().filter_map(|flow| flow.sketch_source.as_ref()) {
        if let Some(transmission) = transmissions.get_mut(&fragment.transmission_index) {
            transmission.merge_fragment(fragment)?;
        } else {
            transmissions.insert(fragment.transmission_index, fragment.clone());
        }
    }
    Ok(transmissions)
}

#[derive(Debug, Clone, Copy)]
struct PreviousBottleneckFlow {
    flow_id: usize,
    release_ns: u64,
}

fn format_sketch_transmission(source: &SketchTransmissionSource) -> String {
    format!(
        "step={}, layer={}, group={},srcs->dsts:{{({})->({})}}",
        source.step,
        source.layer,
        source.group,
        format_gpu_list(&source.srcs),
        format_gpu_list(&source.dsts)
    )
}

fn format_gpu_list(gpus: &[usize]) -> String {
    gpus.iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn complementary_percentages(part_ns: u64, total_ns: u64) -> (Percentage, Percentage) {
    if total_ns == 0 {
        (Percentage(0), Percentage(0))
    } else {
        let part_percentage = Percentage::from_ratio(part_ns, total_ns);
        (part_percentage, part_percentage.complement())
    }
}

fn previous_bottleneck_flow(
    flows: &[crate::schedule::Flow],
    timings: &[FlowTiming],
    flow_id: usize,
) -> Option<PreviousBottleneckFlow> {
    let flow = flows.get(flow_id)?;
    flow.recv_parents
        .iter()
        .copied()
        .filter_map(|parent_id| {
            timings
                .get(parent_id)
                .and_then(|timing| timing.recv_complete_ns)
                .map(|release_ns| PreviousBottleneckFlow {
                    flow_id: parent_id,
                    release_ns,
                })
        })
        .chain(flow.send_parents.iter().copied().filter_map(|parent_id| {
            timings
                .get(parent_id)
                .and_then(|timing| timing.send_complete_ns)
                .map(|release_ns| PreviousBottleneckFlow {
                    flow_id: parent_id,
                    release_ns,
                })
        }))
        .max_by_key(|parent| parent.release_ns)
}

fn fixed_scheduling_delay_ns() -> u64 {
    SIMAI_ENDPOINT_EVENT_DELAY_NS.saturating_add(SIMAI_RDMA_APP_START_DELAY_NS)
}

fn release_parent(
    child: usize,
    parent_finish_ns: u64,
    parent_max_finish: &mut [u64],
    remaining_parents: &mut [usize],
    flow_timings: &mut [FlowTiming],
    events: &mut BinaryHeap<Event>,
    next_event_seq: &mut u64,
) {
    parent_max_finish[child] = parent_max_finish[child].max(parent_finish_ns);
    flow_timings[child].parent_release_ns =
        flow_timings[child].parent_release_ns.max(parent_finish_ns);
    remaining_parents[child] -= 1;
    if remaining_parents[child] == 0 {
        push_event(
            events,
            next_event_seq,
            parent_max_finish[child] + SIMAI_ENDPOINT_EVENT_DELAY_NS,
            EventKind::StartFlow { flow_id: child },
        );
    }
}

fn push_event(
    events: &mut BinaryHeap<Event>,
    next_event_seq: &mut u64,
    time_ns: u64,
    kind: EventKind,
) {
    let seq = *next_event_seq;
    *next_event_seq += 1;
    events.push(Event { time_ns, seq, kind });
}

fn try_start_link(
    link_id: usize,
    now_ns: u64,
    links: &mut [LinkRuntime],
    flow_multiplicities: &[usize],
    routes: &[FlowRoutes],
    flow_timings: &mut [FlowTiming],
    events: &mut BinaryHeap<Event>,
    next_event_seq: &mut u64,
) {
    let link = &mut links[link_id];
    if link.active || link.busy_until_ns > now_ns {
        return;
    }

    let Some(queued) = pop_next_packet(link) else {
        link.active = false;
        return;
    };

    let multiplicity =
        flow_multiplicities[queued.packet.flow_id].saturating_mul(link.load_multiplicity);
    let bytes_per_packet = match queued.packet.kind {
        PacketKind::Data => queued.packet.data_bytes,
        PacketKind::Ack => RDMA_ACK_BYTES_ON_WIRE,
    };
    let bytes = bytes_per_packet.saturating_mul(multiplicity as u64);
    let start_ns = now_ns.max(link.busy_until_ns);
    let wait = start_ns - queued.arrival_ns;
    let serialization_ns = serialization_duration_ns(bytes, link.bandwidth_bps);
    let first_serialization_ns = serialization_duration_ns(bytes_per_packet, link.bandwidth_bps);
    let tx_finish_ns = (start_ns + serialization_ns).max(
        queued
            .arrival_ns
            .saturating_add(queued.packet.batch_span_ns)
            .saturating_add(first_serialization_ns),
    );
    let hop_finish_ns = tx_finish_ns + link.latency_ns;

    link.active = true;
    link.busy_until_ns = tx_finish_ns;
    link.transmissions += multiplicity;
    link.busy_ns += serialization_ns;
    link.queue_wait_ns += wait;
    link.last_finish_ns = hop_finish_ns;
    if queued.packet.kind == PacketKind::Data {
        let timing = &mut flow_timings[queued.packet.flow_id];
        timing.queue_wait_ns = timing.queue_wait_ns.saturating_add(wait);
        // Resource accounting uses the full quotient batch; profile accounting
        // remains the cost of one original SyCCL slice.
        timing.route_busy_ns = timing.route_busy_ns.saturating_add(first_serialization_ns);
        timing.route_latency_ns = timing.route_latency_ns.saturating_add(link.latency_ns);
    }

    push_event(
        events,
        next_event_seq,
        tx_finish_ns,
        EventKind::LinkReady { link_id },
    );

    let host_head_bytes =
        if queued.packet.kind == PacketKind::Data && link.path_kind == LinkPathKind::Host {
            Some(
                queued
                    .packet
                    .data_bytes
                    .saturating_sub(RDMA_DATA_HEADER_BYTES_ON_WIRE)
                    .min(RDMA_PACKET_PAYLOAD_BYTES)
                    .saturating_add(RDMA_DATA_HEADER_BYTES_ON_WIRE),
            )
        } else {
            None
        };
    let first_release_bytes = host_head_bytes
        .filter(|head| *head < bytes_per_packet)
        .unwrap_or(bytes_per_packet);
    let must_pipeline_batch = queued.packet.kind == PacketKind::Data
        && (multiplicity > 1
            || queued.packet.batch_span_ns > 0
            || first_release_bytes < bytes_per_packet);
    if must_pipeline_batch {
        let first_tx_finish_ns = start_ns.saturating_add(serialization_duration_ns(
            first_release_bytes,
            link.bandwidth_bps,
        ));
        let head_finish_ns = first_tx_finish_ns.saturating_add(link.latency_ns);
        let mut packet = queued.packet;
        // `batch_span_ns` represents omitted symmetric copies only.  SyCCL's
        // ordinary host-link head cut-through deliberately does not wait for
        // the same slice's tail before starting the next hop.
        packet.batch_span_ns = tx_finish_ns
            .saturating_sub(start_ns)
            .saturating_sub(first_serialization_ns);
        release_packet_head(packet, head_finish_ns, routes, events, next_event_seq);
        complete_packet_tail(
            packet,
            tx_finish_ns,
            hop_finish_ns,
            true,
            routes,
            events,
            next_event_seq,
        );
    } else {
        complete_packet_transmission(
            queued.packet,
            tx_finish_ns,
            hop_finish_ns,
            routes,
            events,
            next_event_seq,
        );
    }

    link.active = false;
    if !link.ack_queue.is_empty() || has_pending_data(link) {
        push_event(
            events,
            next_event_seq,
            tx_finish_ns,
            EventKind::LinkReady { link_id },
        );
    }
}

fn complete_packet_transmission(
    packet: Packet,
    tx_finish_ns: u64,
    hop_finish_ns: u64,
    routes: &[FlowRoutes],
    events: &mut BinaryHeap<Event>,
    next_event_seq: &mut u64,
) {
    match packet.kind {
        PacketKind::Data => {
            // Send completion is recorded at the end of the first hop.
            if packet.hop_index == 0 && packet.is_last_slice() {
                push_event(
                    events,
                    next_event_seq,
                    tx_finish_ns,
                    EventKind::FlowSendComplete {
                        flow_id: packet.flow_id,
                    },
                );
            }
            let route = &routes[packet.flow_id].forward;
            let next_hop = packet.hop_index + 1;
            if next_hop < route.len() {
                push_event(
                    events,
                    next_event_seq,
                    hop_finish_ns,
                    EventKind::LinkArrive {
                        link_id: route[next_hop],
                        packet: Packet {
                            hop_index: next_hop,
                            remaining_path_ns: routes[packet.flow_id].remaining_after_hop_ns
                                [next_hop],
                            ..packet
                        },
                    },
                );
            } else if packet.is_last_slice() {
                // Destination reached: mark receive complete and enqueue ACK on reverse route.
                push_event(
                    events,
                    next_event_seq,
                    hop_finish_ns,
                    EventKind::FlowRecvComplete {
                        flow_id: packet.flow_id,
                    },
                );
                let ack_route = &routes[packet.flow_id].ack;
                if let Some(first_ack_link) = ack_route.first() {
                    push_event(
                        events,
                        next_event_seq,
                        hop_finish_ns,
                        EventKind::LinkArrive {
                            link_id: *first_ack_link,
                            packet: Packet::ack(packet.flow_id),
                        },
                    );
                }
            }
        }
        PacketKind::Ack => {
            let route = &routes[packet.flow_id].ack;
            let next_hop = packet.hop_index + 1;
            if next_hop < route.len() {
                push_event(
                    events,
                    next_event_seq,
                    hop_finish_ns,
                    EventKind::LinkArrive {
                        link_id: route[next_hop],
                        packet: Packet {
                            hop_index: next_hop,
                            ..packet
                        },
                    },
                );
            }
        }
    }
}

fn release_packet_head(
    packet: Packet,
    head_finish_ns: u64,
    routes: &[FlowRoutes],
    events: &mut BinaryHeap<Event>,
    next_event_seq: &mut u64,
) {
    // Head release allows the next hop to start before full tail completion.
    if packet.kind != PacketKind::Data {
        return;
    }
    let route = &routes[packet.flow_id].forward;
    let next_hop = packet.hop_index + 1;
    if next_hop < route.len() {
        push_event(
            events,
            next_event_seq,
            head_finish_ns,
            EventKind::LinkArrive {
                link_id: route[next_hop],
                packet: Packet {
                    hop_index: next_hop,
                    remaining_path_ns: routes[packet.flow_id].remaining_after_hop_ns[next_hop],
                    ..packet
                },
            },
        );
    }
}

fn complete_packet_tail(
    packet: Packet,
    tx_finish_ns: u64,
    tail_finish_ns: u64,
    head_already_released: bool,
    routes: &[FlowRoutes],
    events: &mut BinaryHeap<Event>,
    next_event_seq: &mut u64,
) {
    match packet.kind {
        PacketKind::Data => {
            // Tail completion gates recv completion and ACK generation.
            if packet.hop_index == 0 && packet.is_last_slice() {
                push_event(
                    events,
                    next_event_seq,
                    tx_finish_ns,
                    EventKind::FlowSendComplete {
                        flow_id: packet.flow_id,
                    },
                );
            }
            let route = &routes[packet.flow_id].forward;
            let next_hop = packet.hop_index + 1;
            if next_hop < route.len() {
                if !head_already_released {
                    release_packet_head(packet, tail_finish_ns, routes, events, next_event_seq);
                }
            } else if packet.is_last_slice() {
                push_event(
                    events,
                    next_event_seq,
                    tail_finish_ns,
                    EventKind::FlowRecvComplete {
                        flow_id: packet.flow_id,
                    },
                );
                let ack_route = &routes[packet.flow_id].ack;
                if let Some(first_ack_link) = ack_route.first() {
                    push_event(
                        events,
                        next_event_seq,
                        tail_finish_ns,
                        EventKind::LinkArrive {
                            link_id: *first_ack_link,
                            packet: Packet::ack(packet.flow_id),
                        },
                    );
                }
            }
        }
        PacketKind::Ack => complete_packet_transmission(
            packet,
            tx_finish_ns,
            tail_finish_ns,
            routes,
            events,
            next_event_seq,
        ),
    }
}

fn pop_next_packet(link: &mut LinkRuntime) -> Option<QueuedPacket> {
    // ACKs are always dequeued before data packets.
    if let Some(ack) = link.ack_queue.pop_front() {
        return Some(ack);
    }
    link.data_queue.pop().map(|entry| entry.queued)
}

fn has_pending_data(link: &LinkRuntime) -> bool {
    !link.data_queue.is_empty()
}

fn enqueue_data(link: &mut LinkRuntime, queued: QueuedPacket) {
    let enqueue_seq = link.next_data_seq;
    link.next_data_seq = link.next_data_seq.saturating_add(1);
    link.data_queue.push(PrioritizedData {
        queued,
        enqueue_seq,
    });
}

fn remaining_path_after_each_hop(
    route: &[usize],
    links: &[LinkRuntime],
    flow_bytes: u64,
) -> Vec<u64> {
    let mut remaining_after_hop_ns = vec![0; route.len()];
    let mut remaining_ns = 0_u64;
    for hop_index in (0..route.len()).rev() {
        remaining_after_hop_ns[hop_index] = remaining_ns;
        let link = &links[route[hop_index]];
        remaining_ns = remaining_ns
            .saturating_add(link.latency_ns)
            .saturating_add(serialization_duration_ns(flow_bytes, link.bandwidth_bps));
    }
    remaining_after_hop_ns
}

fn include_collective_descendants_in_remaining_paths(
    flows: &[crate::schedule::Flow],
    links: &[LinkRuntime],
    routes: &mut [FlowRoutes],
) {
    let own_path_ns: Vec<_> = flows
        .iter()
        .zip(routes.iter())
        .map(|(flow, route)| {
            let flow_bytes = flow
                .size_bytes
                .saturating_add(RDMA_DATA_HEADER_BYTES_ON_WIRE);
            route.forward.iter().fold(0_u64, |total, link_id| {
                let link = &links[*link_id];
                total
                    .saturating_add(link.latency_ns)
                    .saturating_add(serialization_duration_ns(flow_bytes, link.bandwidth_bps))
            })
        })
        .collect();
    let mut longest_from_flow_start_ns = vec![0_u64; flows.len()];
    for flow_id in (0..flows.len()).rev() {
        let descendant_ns = flows[flow_id]
            .children
            .iter()
            .map(|child_id| {
                debug_assert!(*child_id > flow_id);
                longest_from_flow_start_ns[*child_id]
            })
            .max()
            .unwrap_or(0);
        for remaining_ns in &mut routes[flow_id].remaining_after_hop_ns {
            *remaining_ns = remaining_ns.saturating_add(descendant_ns);
        }
        longest_from_flow_start_ns[flow_id] = own_path_ns[flow_id].saturating_add(descendant_ns);
    }
}

fn serialization_duration_ns(bytes: u64, bandwidth_bps: u64) -> u64 {
    // Convert bytes and bandwidth into a serialization duration.
    if bytes == 0 {
        return 0;
    }
    let bits = (bytes as u128) * 8;
    let serialized = bits * 1_000_000_000_u128;
    serialized.div_ceil(bandwidth_bps as u128) as u64
}

fn make_link_runtime(
    bandwidth_bps: u64,
    latency_ns: u64,
    path_kind: LinkPathKind,
    load_multiplicity: usize,
) -> LinkRuntime {
    LinkRuntime {
        bandwidth_bps,
        latency_ns,
        load_multiplicity,
        busy_until_ns: 0,
        active: false,
        path_kind,
        data_queue: BinaryHeap::new(),
        next_data_seq: 0,
        ack_queue: VecDeque::new(),
        transmissions: 0,
        busy_ns: 0,
        queue_wait_ns: 0,
        last_finish_ns: 0,
    }
}
