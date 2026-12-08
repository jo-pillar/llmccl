use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::fmt;

use anyhow::{anyhow, Result};
use serde::{de::Error as _, Deserialize, Deserializer, Serialize, Serializer};

use crate::config::SimConfig;
use crate::schedule::{build_flows, SketchTransmissionSource, TranslatedSchedule};
use crate::sketch::{
    sketch_to_allgather_symmetry_schedule, sketches_to_translated_schedule, SketchGraph,
};
use crate::topology::{SymmetryQuotient, Topology};

const SIMAI_ENDPOINT_EVENT_DELAY_NS: u64 = 10;
const SIMAI_RDMA_APP_START_DELAY_NS: u64 = 3_000;
const ORIGIN_SLICE_SIZE_BYTES: u64 = 1 << 19;
const RDMA_PACKET_PAYLOAD_BYTES: u64 = 9_000;
const RDMA_DATA_HEADER_BYTES_ON_WIRE: u64 = 52;
const RDMA_ACK_BYTES_ON_WIRE: u64 = 60;
const MAX_BOTTLENECK_PROFILE_ENTRIES: usize = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LinkKey {
    pub src: usize,
    pub dst: usize,
}

impl LinkKey {
    pub fn new(src: usize, dst: usize) -> Self {
        Self { src, dst }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RouteKind {
    SameHost,
    CrossHost,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationResult {
    pub time_us: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bottleneck_profile: Vec<BottleneckProfile>,
    #[serde(skip)]
    logical_flow_count: usize,
    #[serde(skip)]
    simulated_flow_count: usize,
}

impl SimulationResult {
    /// Number of flows represented by this result after logical sketch expansion.
    pub fn logical_flow_count(&self) -> usize {
        self.logical_flow_count
    }

    /// Number of flow states actually processed by the event simulator.
    pub fn simulated_flow_count(&self) -> usize {
        self.simulated_flow_count
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BottleneckProfile {
    pub sketch_transmission: ProfiledSketchTransmission,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfiledSketchTransmission {
    pub transmission_index: usize,
    pub sketch: String,
    pub profile_data: BottleneckProfileData,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BottleneckProfileData {
    pub propagation_delay_portion: Percentage,
    pub transmission_time_portion: TransmissionTimeBreakdown,
    pub total_time_share: Percentage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransmissionTimeBreakdown {
    #[serde(rename = "serialize_time")]
    pub serialize_time_portion: Percentage,
    #[serde(rename = "queue_wait")]
    pub queue_wait_portion: Percentage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Percentage(u8);

impl Percentage {
    fn from_ratio(part_ns: u64, total_ns: u64) -> Self {
        if total_ns == 0 {
            return Self(0);
        }
        let rounded = ((part_ns as u128 * 100 + total_ns as u128 / 2) / total_ns as u128).min(100);
        Self(rounded as u8)
    }

    pub fn value(self) -> u8 {
        self.0
    }
}

impl fmt::Display for Percentage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}%", self.0)
    }
}

impl Serialize for Percentage {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for Percentage {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let rendered = String::deserialize(deserializer)?;
        let value = rendered
            .strip_suffix('%')
            .ok_or_else(|| D::Error::custom("percentage must end with '%'"))?
            .parse::<u8>()
            .map_err(D::Error::custom)?;
        if value > 100 {
            return Err(D::Error::custom("percentage must be between 0% and 100%"));
        }
        Ok(Self(value))
    }
}

#[derive(Debug, Clone)]
struct SketchTransmissionTiming {
    source: SketchTransmissionSource,
    components: TransmissionTimingComponents,
}

#[derive(Debug, Clone)]
struct SketchTransmissionProfileTiming {
    source: SketchTransmissionSource,
    components: TransmissionTimingComponents,
    critical_chain_ns: u64,
}

#[derive(Debug, Clone, Copy)]
struct CriticalFlowContribution {
    flow_id: usize,
    duration_ns: u64,
}

#[derive(Debug, Clone, Copy, Default)]
struct TransmissionTimingComponents {
    propagation_delay_ns: u64,
    serialize_time_ns: u64,
    queue_wait_ns: u64,
}

#[derive(Debug, Clone, Copy)]
struct ProfileComponentPercentages {
    propagation_delay: Percentage,
    serialize_time: Percentage,
    queue_wait: Percentage,
}

impl TransmissionTimingComponents {
    fn add_flow_timing(&mut self, timing: &FlowTiming) {
        self.propagation_delay_ns = self
            .propagation_delay_ns
            .saturating_add(timing.route_latency_ns)
            .saturating_add(fixed_scheduling_delay_ns());
        self.serialize_time_ns = self.serialize_time_ns.saturating_add(timing.route_busy_ns);
        self.queue_wait_ns = self.queue_wait_ns.saturating_add(timing.queue_wait_ns);
    }

    fn apportioned_percentages(self) -> ProfileComponentPercentages {
        let parts_ns = [
            self.propagation_delay_ns,
            self.serialize_time_ns,
            self.queue_wait_ns,
        ];
        let total_ns: u128 = parts_ns.iter().map(|part| *part as u128).sum();
        if total_ns == 0 {
            return ProfileComponentPercentages {
                propagation_delay: Percentage(0),
                serialize_time: Percentage(0),
                queue_wait: Percentage(0),
            };
        }

        let mut percentages = [0_u8; 3];
        let mut remainders = [0_u128; 3];
        let mut allocated = 0_u8;
        for (index, part_ns) in parts_ns.into_iter().enumerate() {
            let scaled = part_ns as u128 * 100;
            percentages[index] = (scaled / total_ns) as u8;
            remainders[index] = scaled % total_ns;
            allocated = allocated.saturating_add(percentages[index]);
        }

        for _ in 0..100_u8.saturating_sub(allocated) {
            let mut largest_remainder_index = 0;
            for index in 1..remainders.len() {
                if remainders[index] > remainders[largest_remainder_index] {
                    largest_remainder_index = index;
                }
            }
            percentages[largest_remainder_index] += 1;
            remainders[largest_remainder_index] = 0;
        }

        ProfileComponentPercentages {
            propagation_delay: Percentage(percentages[0]),
            serialize_time: Percentage(percentages[1]),
            queue_wait: Percentage(percentages[2]),
        }
    }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LinkPathKind {
    Host,
    Nic,
    Net,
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

enum NetworkMode {
    Physical,
    AllgatherSymmetry {
        topology: Box<Topology>,
        quotient: Box<SymmetryQuotient>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProfileMode {
    Disabled,
    CriticalChain,
    OriginalSketchTransmissions,
}

struct SymmetryMetadata {
    send_multiplicities: Vec<usize>,
    profile_sources: HashMap<usize, Vec<SketchTransmissionSource>>,
}

pub fn simulate_case(
    config: &SimConfig,
    schedule: &TranslatedSchedule,
) -> Result<SimulationResult> {
    simulate_case_with_profile_mode(config, schedule, ProfileMode::CriticalChain)
}

pub fn simulate_case_without_profile(
    config: &SimConfig,
    schedule: &TranslatedSchedule,
) -> Result<SimulationResult> {
    simulate_case_with_profile_mode(config, schedule, ProfileMode::Disabled)
}

fn simulate_case_with_profile_mode(
    config: &SimConfig,
    schedule: &TranslatedSchedule,
    profile_mode: ProfileMode,
) -> Result<SimulationResult> {
    simulate_schedule(
        config,
        schedule,
        NetworkMode::Physical,
        schedule.sends.len(),
        profile_mode,
        None,
    )
}

fn simulate_schedule(
    config: &SimConfig,
    schedule: &TranslatedSchedule,
    network_mode: NetworkMode,
    logical_flow_count: usize,
    profile_mode: ProfileMode,
    symmetry: Option<SymmetryMetadata>,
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
    let (topo, quotient) = match network_mode {
        NetworkMode::Physical => (Topology::from_config(config)?, None),
        NetworkMode::AllgatherSymmetry { topology, quotient } => (*topology, Some(*quotient)),
    };
    let (mut links, physical_link_to_simulated) = match quotient {
        None => {
            let link_pairs = topo.link_runtimes();
            let links = link_pairs
                .into_iter()
                .map(|(_, runtime)| runtime)
                .collect::<Vec<_>>();
            let identity = (0..links.len()).collect::<Vec<_>>();
            (links, identity)
        }
        Some(quotient) => (quotient.links, quotient.physical_link_to_orbit),
    };
    // Precompute forward and ACK link sequences for each flow.
    let mut route_cache = Vec::with_capacity(graph.flows.len());
    for flow in &graph.flows {
        let forward = topo
            .route_link_ids(flow.src, flow.dst)?
            .into_iter()
            .map(|link_id| physical_link_to_simulated[link_id])
            .collect::<Vec<_>>();
        let ack = topo
            .route_link_ids(flow.dst, flow.src)?
            .into_iter()
            .map(|link_id| physical_link_to_simulated[link_id])
            .collect();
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
                    // ACKs use a separate queue and are prioritized over data.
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
    let bottleneck_profile = match profile_mode {
        ProfileMode::Disabled => Vec::new(),
        ProfileMode::CriticalChain => build_bottleneck_profile(
            &graph.flows,
            &flow_timings,
            critical_flow_id,
            finish_time_ns,
        )?,
        ProfileMode::OriginalSketchTransmissions => build_original_sketch_transmission_profiles(
            &graph.flows,
            &flow_timings,
            critical_flow_id,
            finish_time_ns,
            symmetry.as_ref().map(|metadata| &metadata.profile_sources),
        )?,
    };

    Ok(SimulationResult {
        time_us: finish_time_ns as f64 / 1000.0,
        bottleneck_profile,
        logical_flow_count,
        simulated_flow_count: graph.flows.len(),
    })
}

/// Simulate a compact sketch by quotienting equivalent transmissions, roots,
/// and links while carrying their omitted load as multiplicity.
pub fn simulate_sketch_case(config: &SimConfig, sketch: &SketchGraph) -> Result<SimulationResult> {
    simulate_sketch_case_with_profile_mode(config, sketch, true)
}

pub fn simulate_sketch_case_without_profile(
    config: &SimConfig,
    sketch: &SketchGraph,
) -> Result<SimulationResult> {
    simulate_sketch_case_with_profile_mode(config, sketch, false)
}

fn simulate_sketch_case_with_profile_mode(
    config: &SimConfig,
    sketch: &SketchGraph,
    include_profile: bool,
) -> Result<SimulationResult> {
    if config.coll_name == "allgather" {
        let topology = Topology::from_config(config)?;
        let quotient = topology.allgather_root_symmetry_quotient()?;
        let representative_roots = quotient.representative_roots.clone();
        let plan = sketch_to_allgather_symmetry_schedule(sketch, config, &representative_roots)?;
        return simulate_schedule(
            config,
            &plan.schedule,
            NetworkMode::AllgatherSymmetry {
                topology: Box::new(topology),
                quotient: Box::new(quotient),
            },
            plan.logical_flow_count,
            if include_profile {
                ProfileMode::OriginalSketchTransmissions
            } else {
                ProfileMode::Disabled
            },
            Some(SymmetryMetadata {
                send_multiplicities: plan.send_multiplicities,
                profile_sources: plan.profile_sources,
            }),
        );
    }

    let schedule = sketches_to_translated_schedule(std::slice::from_ref(sketch), config)?;
    let logical_flow_count = schedule.sends.len();
    simulate_schedule(
        config,
        &schedule,
        NetworkMode::Physical,
        logical_flow_count,
        if include_profile {
            ProfileMode::CriticalChain
        } else {
            ProfileMode::Disabled
        },
        None,
    )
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
    let critical_chain =
        critical_flow_chain(flows, timings, critical_flow_id, collective_finish_ns);
    let critical_chain_ns_by_transmission =
        critical_chain_ns_by_transmission(flows, &critical_chain);
    let flow_ids = critical_chain
        .iter()
        .map(|contribution| contribution.flow_id);
    let transmission_timings = collect_sketch_transmission_timings(flows, timings, flow_ids)?
        .into_iter()
        .map(|timing| SketchTransmissionProfileTiming {
            critical_chain_ns: critical_chain_ns_by_transmission
                .get(&timing.source.transmission_index)
                .copied()
                .unwrap_or(0),
            source: timing.source,
            components: timing.components,
        })
        .collect();
    Ok(render_transmission_profiles(
        transmission_timings,
        collective_finish_ns,
    ))
}

fn build_original_sketch_transmission_profiles(
    flows: &[crate::schedule::Flow],
    timings: &[FlowTiming],
    critical_flow_id: Option<usize>,
    collective_finish_ns: u64,
    profile_sources: Option<&HashMap<usize, Vec<SketchTransmissionSource>>>,
) -> Result<Vec<BottleneckProfile>> {
    let critical_chain = critical_flow_id
        .map(|flow_id| critical_flow_chain(flows, timings, flow_id, collective_finish_ns))
        .unwrap_or_default();
    let critical_chain_ns_by_transmission =
        critical_chain_ns_by_transmission(flows, &critical_chain);
    let representative_flow_ids = flows
        .iter()
        .filter(|flow| flow.src_chunk == 0)
        .map(|flow| flow.id);
    let representative_timings =
        collect_sketch_transmission_timings(flows, timings, representative_flow_ids)?;
    let mut transmission_timings = Vec::new();
    for timing in representative_timings {
        let critical_chain_ns = critical_chain_ns_by_transmission
            .get(&timing.source.transmission_index)
            .copied()
            .unwrap_or(0);
        let represented_sources =
            profile_sources.and_then(|sources| sources.get(&timing.source.transmission_index));
        if let Some(represented_sources) = represented_sources {
            transmission_timings.extend(represented_sources.iter().cloned().map(|source| {
                SketchTransmissionProfileTiming {
                    source,
                    components: timing.components,
                    critical_chain_ns,
                }
            }));
        } else {
            transmission_timings.push(SketchTransmissionProfileTiming {
                source: timing.source,
                components: timing.components,
                critical_chain_ns,
            });
        }
    }
    transmission_timings.sort_by_key(|timing| timing.source.transmission_index);
    Ok(render_transmission_profiles(
        transmission_timings,
        collective_finish_ns,
    ))
}

fn collect_sketch_transmission_timings(
    flows: &[crate::schedule::Flow],
    timings: &[FlowTiming],
    flow_ids: impl IntoIterator<Item = usize>,
) -> Result<Vec<SketchTransmissionTiming>> {
    let original_transmissions = collect_original_sketch_transmissions(flows)?;
    let mut transmission_timings = Vec::<SketchTransmissionTiming>::new();
    let mut position_by_transmission = HashMap::<usize, usize>::new();

    for flow_id in flow_ids {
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
                    components: TransmissionTimingComponents::default(),
                });
                position
            }
        };
        let aggregate = &mut transmission_timings[position];
        aggregate.components.add_flow_timing(timing);
    }
    transmission_timings.sort_by_key(|timing| timing.source.transmission_index);
    Ok(transmission_timings)
}

fn render_transmission_profiles(
    mut transmission_timings: Vec<SketchTransmissionProfileTiming>,
    collective_finish_ns: u64,
) -> Vec<BottleneckProfile> {
    transmission_timings.sort_by(|left, right| {
        right
            .critical_chain_ns
            .cmp(&left.critical_chain_ns)
            .then_with(|| {
                left.source
                    .transmission_index
                    .cmp(&right.source.transmission_index)
            })
    });
    transmission_timings.truncate(MAX_BOTTLENECK_PROFILE_ENTRIES);

    transmission_timings
        .into_iter()
        .map(|timing| {
            let percentages = timing.components.apportioned_percentages();
            BottleneckProfile {
                sketch_transmission: ProfiledSketchTransmission {
                    transmission_index: timing.source.transmission_index,
                    sketch: format_sketch_transmission(&timing.source),
                    profile_data: BottleneckProfileData {
                        propagation_delay_portion: percentages.propagation_delay,
                        transmission_time_portion: TransmissionTimeBreakdown {
                            serialize_time_portion: percentages.serialize_time,
                            queue_wait_portion: percentages.queue_wait,
                        },
                        total_time_share: Percentage::from_ratio(
                            timing.critical_chain_ns,
                            collective_finish_ns,
                        ),
                    },
                },
            }
        })
        .collect()
}

fn critical_flow_chain(
    flows: &[crate::schedule::Flow],
    timings: &[FlowTiming],
    critical_flow_id: usize,
    collective_finish_ns: u64,
) -> Vec<CriticalFlowContribution> {
    let mut contributions = Vec::new();
    let mut seen = HashSet::new();
    let mut current = Some(critical_flow_id);
    let mut contribution_end_ns = collective_finish_ns;
    while let Some(flow_id) = current {
        if !seen.insert(flow_id) {
            break;
        }
        let parent = previous_bottleneck_flow(flows, timings, flow_id);
        let contribution_start_ns = parent.map(|parent| parent.release_ns).unwrap_or(0);
        contributions.push(CriticalFlowContribution {
            flow_id,
            duration_ns: contribution_end_ns.saturating_sub(contribution_start_ns),
        });
        contribution_end_ns = contribution_start_ns;
        current = parent.map(|parent| parent.flow_id);
    }
    contributions.reverse();
    contributions
}

fn critical_chain_ns_by_transmission(
    flows: &[crate::schedule::Flow],
    critical_chain: &[CriticalFlowContribution],
) -> HashMap<usize, u64> {
    let mut contributions = HashMap::<usize, u64>::new();
    for contribution in critical_chain {
        let Some(source) = flows
            .get(contribution.flow_id)
            .and_then(|flow| flow.sketch_source.as_ref())
        else {
            continue;
        };
        let total = contributions.entry(source.transmission_index).or_default();
        *total = total.saturating_add(contribution.duration_ns);
    }
    contributions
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
    let bytes_per_flow = match queued.packet.kind {
        PacketKind::Data => queued.packet.data_bytes,
        PacketKind::Ack => RDMA_ACK_BYTES_ON_WIRE,
    };
    let bytes = bytes_per_flow.saturating_mul(multiplicity as u64);
    let start_ns = now_ns.max(link.busy_until_ns);
    let wait = start_ns - queued.arrival_ns;
    let serialization_ns = serialization_duration_ns(bytes, link.bandwidth_bps);
    let first_serialization_ns = serialization_duration_ns(bytes_per_flow, link.bandwidth_bps);
    let tx_finish_ns = if queued.packet.kind == PacketKind::Data && multiplicity > 1 {
        (start_ns + serialization_ns).max(
            queued
                .arrival_ns
                .saturating_add(queued.packet.batch_span_ns)
                .saturating_add(first_serialization_ns),
        )
    } else {
        start_ns + serialization_ns
    };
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
        // Link accounting uses the whole weighted batch, while profile data
        // remains the cost of one original sketch flow that the representative
        // stands for.
        timing.route_busy_ns = timing.route_busy_ns.saturating_add(first_serialization_ns);
        timing.route_latency_ns = timing.route_latency_ns.saturating_add(link.latency_ns);
    }

    push_event(
        events,
        next_event_seq,
        tx_finish_ns,
        EventKind::LinkReady { link_id },
    );

    let head_bytes =
        if queued.packet.kind == PacketKind::Data && link.path_kind == LinkPathKind::Host {
            Some(
                queued
                    .packet
                    .data_bytes
                    .saturating_sub(RDMA_DATA_HEADER_BYTES_ON_WIRE)
                    .min(RDMA_PACKET_PAYLOAD_BYTES)
                    .saturating_add(RDMA_DATA_HEADER_BYTES_ON_WIRE),
            )
        } else if queued.packet.kind == PacketKind::Data && multiplicity > 1 {
            Some(bytes_per_flow)
        } else {
            None
        };
    if let Some(head_bytes) = head_bytes.filter(|head| *head < bytes) {
        let head_tx_finish_ns =
            start_ns.saturating_add(serialization_duration_ns(head_bytes, link.bandwidth_bps));
        let mut packet = queued.packet;
        packet.batch_span_ns = packet
            .batch_span_ns
            .max(tx_finish_ns.saturating_sub(head_tx_finish_ns));
        release_packet_head(
            packet,
            head_tx_finish_ns.saturating_add(link.latency_ns),
            routes,
            events,
            next_event_seq,
        );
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

pub(crate) fn make_link_runtime(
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

#[cfg(test)]
mod percentage_tests {
    use super::{FlowTiming, Percentage, TransmissionTimingComponents};

    #[test]
    fn rounds_ratios_and_handles_zero_totals() {
        assert_eq!(Percentage::from_ratio(1, 3).value(), 33);
        assert_eq!(Percentage::from_ratio(2, 3).value(), 67);
        assert_eq!(Percentage::from_ratio(1, 200).value(), 1);
        assert_eq!(Percentage::from_ratio(0, 0).value(), 0);
        assert_eq!(Percentage::from_ratio(u64::MAX, u64::MAX).value(), 100);
    }

    #[test]
    fn serializes_as_a_bounded_percentage_string() {
        let percentage = Percentage::from_ratio(1, 3);

        assert_eq!(serde_json::to_string(&percentage).unwrap(), "\"33%\"");
        assert_eq!(
            serde_json::from_str::<Percentage>("\"33%\"")
                .unwrap()
                .value(),
            33
        );
        assert!(serde_json::from_str::<Percentage>("\"101%\"").is_err());
        assert!(serde_json::from_str::<Percentage>("\"not-a-percentage\"").is_err());
    }

    #[test]
    fn apportions_profile_components_to_exactly_one_hundred_percent() {
        let exact = TransmissionTimingComponents {
            propagation_delay_ns: 22,
            serialize_time_ns: 55,
            queue_wait_ns: 23,
        }
        .apportioned_percentages();
        assert_eq!(exact.propagation_delay.value(), 22);
        assert_eq!(exact.serialize_time.value(), 55);
        assert_eq!(exact.queue_wait.value(), 23);

        let tied = TransmissionTimingComponents {
            propagation_delay_ns: 1,
            serialize_time_ns: 1,
            queue_wait_ns: 1,
        }
        .apportioned_percentages();
        assert_eq!(tied.propagation_delay.value(), 34);
        assert_eq!(tied.serialize_time.value(), 33);
        assert_eq!(tied.queue_wait.value(), 33);

        let zero = TransmissionTimingComponents::default().apportioned_percentages();
        assert_eq!(zero.propagation_delay.value(), 0);
        assert_eq!(zero.serialize_time.value(), 0);
        assert_eq!(zero.queue_wait.value(), 0);
    }

    #[test]
    fn maps_flow_timing_metrics_to_their_named_profile_components() {
        let mut components = TransmissionTimingComponents::default();
        components.add_flow_timing(&FlowTiming {
            route_latency_ns: 7,
            route_busy_ns: 55,
            queue_wait_ns: 23,
            ..FlowTiming::default()
        });

        assert_eq!(
            components.propagation_delay_ns,
            7 + super::fixed_scheduling_delay_ns()
        );
        assert_eq!(components.serialize_time_ns, 55);
        assert_eq!(components.queue_wait_ns, 23);
    }
}

#[cfg(test)]
mod symmetry_accounting_tests {
    use std::collections::BinaryHeap;

    use super::{
        enqueue_data, make_link_runtime, try_start_link, FlowRoutes, FlowTiming, LinkPathKind,
        Packet, PacketKind, QueuedPacket, RDMA_DATA_HEADER_BYTES_ON_WIRE,
    };

    fn data_packet() -> Packet {
        Packet {
            flow_id: 0,
            kind: PacketKind::Data,
            hop_index: 0,
            data_bytes: 100 + RDMA_DATA_HEADER_BYTES_ON_WIRE,
            slice_index: 0,
            slice_count: 1,
            epoch: 0,
            remaining_path_ns: 0,
            batch_span_ns: 0,
        }
    }

    #[test]
    fn prioritized_batch_keeps_resource_load_but_profiles_one_original_slice() {
        let bandwidth_bps = 8_000_000_000;
        let mut links = vec![make_link_runtime(bandwidth_bps, 0, LinkPathKind::Net, 1)];
        enqueue_data(
            &mut links[0],
            QueuedPacket {
                packet: data_packet(),
                arrival_ns: 0,
            },
        );
        let routes = vec![FlowRoutes {
            forward: vec![0],
            ack: Vec::new(),
            cross_host: false,
            remaining_after_hop_ns: vec![0],
        }];
        let mut timings = vec![FlowTiming::default()];
        let mut events = BinaryHeap::new();
        let mut next_event_seq = 0;

        try_start_link(
            0,
            0,
            &mut links,
            &[3],
            &routes,
            &mut timings,
            &mut events,
            &mut next_event_seq,
        );

        let per_flow_ns = 100 + RDMA_DATA_HEADER_BYTES_ON_WIRE;
        assert_eq!(timings[0].route_busy_ns, per_flow_ns);
        assert_eq!(links[0].busy_ns, per_flow_ns * 3);
        assert_eq!(links[0].transmissions, 3);
    }
}
