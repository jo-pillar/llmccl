use std::collections::{HashMap, HashSet};

use anyhow::{anyhow, Result};

use crate::config::{spec_to_bps, spec_to_ns, SimConfig, TopologyKind};
use crate::simulator::{make_link_runtime, LinkKey, LinkPathKind, RouteKind};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Route {
    pub kind: RouteKind,
    pub links: Vec<LinkKey>,
}

#[derive(Debug, Clone)]
pub struct Topology {
    gpus_per_host: usize,
    host_count: usize,
    nics_per_host: usize,
    rail_count: usize,
    gpu_count: usize,
    nvswitch_base: usize,
    nic_base: usize,
    rail_base: usize,
    spine_base: usize,
    topology: TopologyKind,
    links: Vec<(LinkKey, u64, u64, LinkPathKind)>,
    link_ids: HashMap<LinkKey, usize>,
}

pub(crate) struct SymmetryQuotient {
    pub links: Vec<crate::simulator::LinkRuntime>,
    pub physical_link_to_orbit: Vec<usize>,
    pub representative_roots: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Translation {
    host: usize,
    local_gpu: usize,
}

#[derive(Debug, Clone, Copy)]
enum TranslationAxis {
    Host,
    LocalGpu,
}

struct DisjointSet {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl DisjointSet {
    fn new(len: usize) -> Self {
        Self {
            parent: (0..len).collect(),
            rank: vec![0; len],
        }
    }

    fn find(&mut self, value: usize) -> usize {
        if self.parent[value] != value {
            self.parent[value] = self.find(self.parent[value]);
        }
        self.parent[value]
    }

    fn union(&mut self, left: usize, right: usize) {
        let left_root = self.find(left);
        let right_root = self.find(right);
        if left_root == right_root {
            return;
        }
        match self.rank[left_root].cmp(&self.rank[right_root]) {
            std::cmp::Ordering::Less => self.parent[left_root] = right_root,
            std::cmp::Ordering::Greater => self.parent[right_root] = left_root,
            std::cmp::Ordering::Equal => {
                self.parent[right_root] = left_root;
                self.rank[left_root] += 1;
            }
        }
    }
}

impl Topology {
    pub fn from_config(config: &SimConfig) -> Result<Self> {
        let gpu_count = config.hosts.host_num * config.hosts.gpus_per_host;
        if gpu_count == 0 {
            return Err(anyhow!("empty topology"));
        }
        let nvswitch_base = gpu_count;
        let nic_base = nvswitch_base + config.hosts.host_num;
        let rail_base = nic_base + config.hosts.host_num * config.hosts.nics_per_host;
        let spine_base = rail_base + config.rail_count;
        let mut topo = Self {
            gpus_per_host: config.hosts.gpus_per_host,
            host_count: config.hosts.host_num,
            nics_per_host: config.hosts.nics_per_host,
            rail_count: config.rail_count,
            gpu_count,
            nvswitch_base,
            nic_base,
            rail_base,
            spine_base,
            topology: config.topology,
            links: Vec::new(),
            link_ids: HashMap::new(),
        };

        let host_bw = spec_to_bps(config.host.bw_mbpus);
        let host_lat = spec_to_ns(config.host.lat_us);
        let nic_bw = spec_to_bps(config.nic.bw_mbpus);
        let nic_lat = spec_to_ns(config.nic.lat_us);
        let net_bw = spec_to_bps(config.net.bw_mbpus);
        let net_lat = spec_to_ns(config.net.lat_us);
        let spine_spec = config.spine.unwrap_or(config.net);
        let spine_bw = spec_to_bps(spine_spec.bw_mbpus);
        let spine_lat = spec_to_ns(spine_spec.lat_us);

        for host in 0..config.hosts.host_num {
            let nvswitch = topo.nvswitch_id(host);
            for nic_index in 0..config.hosts.nics_per_host {
                let nic = topo.nic_id(host, nic_index);
                let leaf = topo.leaf_id_for_host_nic(host, nic_index);
                topo.add_bidirectional(nic, leaf, net_bw, net_lat, LinkPathKind::Net);
            }
            for local_gpu in 0..config.hosts.gpus_per_host {
                let gpu = host * config.hosts.gpus_per_host + local_gpu;
                let nic = topo.nic_id(host, topo.nic_index_for_local_gpu(local_gpu));
                topo.add_bidirectional(gpu, nvswitch, host_bw, host_lat, LinkPathKind::Host);
                topo.add_bidirectional(gpu, nic, nic_bw, nic_lat, LinkPathKind::Nic);
            }
        }
        if config.topology == TopologyKind::Clos {
            for leaf in 0..config.rail_count {
                let leaf_id = topo.rail_id(leaf);
                let spine_id = topo.spine_id(0);
                topo.add_bidirectional(leaf_id, spine_id, spine_bw, spine_lat, LinkPathKind::Net);
            }
        }

        Ok(topo)
    }

    pub fn route(&self, src_gpu: usize, dst_gpu: usize) -> Result<Route> {
        if src_gpu >= self.gpu_count || dst_gpu >= self.gpu_count {
            return Err(anyhow!(
                "GPU route out of range: {} -> {}",
                src_gpu,
                dst_gpu
            ));
        }
        if src_gpu == dst_gpu {
            return Ok(Route {
                kind: RouteKind::SameHost,
                links: Vec::new(),
            });
        }

        let src_host = src_gpu / self.gpus_per_host;
        let dst_host = dst_gpu / self.gpus_per_host;
        // Same-host routes go via NVSwitch; cross-host routes go via NIC and rail.
        if src_host == dst_host {
            let nvswitch = self.nvswitch_id(src_host);
            Ok(Route {
                kind: RouteKind::SameHost,
                links: vec![
                    LinkKey::new(src_gpu, nvswitch),
                    LinkKey::new(nvswitch, dst_gpu),
                ],
            })
        } else {
            let src_local = src_gpu % self.gpus_per_host;
            let dst_local = dst_gpu % self.gpus_per_host;
            let src_nic = self.nic_id(src_host, self.nic_index_for_local_gpu(src_local));
            let dst_nic = self.nic_id(dst_host, self.nic_index_for_local_gpu(dst_local));
            match self.topology {
                TopologyKind::Multirail => {
                    let rail = self.rail_id(self.nic_index_for_local_gpu(src_local));
                    Ok(Route {
                        kind: RouteKind::CrossHost,
                        links: vec![
                            LinkKey::new(src_gpu, src_nic),
                            LinkKey::new(src_nic, rail),
                            LinkKey::new(rail, dst_nic),
                            LinkKey::new(dst_nic, dst_gpu),
                        ],
                    })
                }
                TopologyKind::Clos => {
                    let src_leaf = self.leaf_id_for_host(src_host);
                    let dst_leaf = self.leaf_id_for_host(dst_host);
                    let mut links = vec![
                        LinkKey::new(src_gpu, src_nic),
                        LinkKey::new(src_nic, src_leaf),
                    ];
                    if src_leaf != dst_leaf {
                        let spine = self.spine_id(0);
                        links.push(LinkKey::new(src_leaf, spine));
                        links.push(LinkKey::new(spine, dst_leaf));
                    }
                    links.push(LinkKey::new(dst_leaf, dst_nic));
                    links.push(LinkKey::new(dst_nic, dst_gpu));
                    Ok(Route {
                        kind: RouteKind::CrossHost,
                        links,
                    })
                }
            }
        }
    }

    pub(crate) fn route_link_ids(&self, src_gpu: usize, dst_gpu: usize) -> Result<Vec<usize>> {
        let route = self.route(src_gpu, dst_gpu)?;
        route
            .links
            .iter()
            .map(|key| {
                self.link_ids.get(key).copied().ok_or_else(|| {
                    anyhow!("route references missing link {} -> {}", key.src, key.dst)
                })
            })
            .collect()
    }

    pub(crate) fn link_runtimes(&self) -> Vec<(LinkKey, crate::simulator::LinkRuntime)> {
        self.links
            .iter()
            .map(|(key, bw, lat, path_kind)| (*key, make_link_runtime(*bw, *lat, *path_kind, 1)))
            .collect()
    }

    pub(crate) fn allgather_root_symmetry_quotient(&self) -> Result<SymmetryQuotient> {
        let generators = self.translation_generators()?;
        let translations = self.generated_translations(&generators);

        let mut gpu_sets = DisjointSet::new(self.gpu_count);
        for generator in &generators {
            for gpu in 0..self.gpu_count {
                gpu_sets.union(gpu, self.translate_gpu(gpu, *generator));
            }
        }
        let mut gpu_orbit_roots = HashSet::new();
        let mut representative_roots = Vec::new();
        for gpu in 0..self.gpu_count {
            let root = gpu_sets.find(gpu);
            if gpu_orbit_roots.insert(root) {
                representative_roots.push(gpu);
            }
        }

        let mut link_sets = DisjointSet::new(self.links.len());
        for generator in &generators {
            let node_map = self
                .translated_nodes(*generator)
                .ok_or_else(|| anyhow!("invalid topology translation {generator:?}"))?;
            for (link_id, (key, ..)) in self.links.iter().enumerate() {
                let translated = LinkKey::new(node_map[key.src], node_map[key.dst]);
                let translated_id = self.link_ids.get(&translated).copied().ok_or_else(|| {
                    anyhow!(
                        "topology translation maps {} -> {} to a missing link",
                        key.src,
                        key.dst
                    )
                })?;
                link_sets.union(link_id, translated_id);
            }
        }

        let mut orbit_ids = HashMap::<usize, usize>::new();
        let mut orbit_representatives = Vec::new();
        let mut physical_link_to_orbit = Vec::with_capacity(self.links.len());
        for link_id in 0..self.links.len() {
            let orbit_root = link_sets.find(link_id);
            let orbit_id = if let Some(orbit_id) = orbit_ids.get(&orbit_root) {
                *orbit_id
            } else {
                let orbit_id = orbit_representatives.len();
                orbit_ids.insert(orbit_root, orbit_id);
                orbit_representatives.push(link_id);
                orbit_id
            };
            physical_link_to_orbit.push(orbit_id);
        }
        let mut orbit_sizes = vec![0_usize; orbit_representatives.len()];
        for orbit_id in &physical_link_to_orbit {
            orbit_sizes[*orbit_id] += 1;
        }
        let links = orbit_representatives
            .into_iter()
            .enumerate()
            .map(|(orbit_id, link_id)| {
                let (_, bandwidth_bps, latency_ns, path_kind) = self.links[link_id];
                let orbit_size = orbit_sizes[orbit_id];
                if !translations.len().is_multiple_of(orbit_size) {
                    return Err(anyhow!(
                        "topology symmetry group size {} is not divisible by link orbit size {}",
                        translations.len(),
                        orbit_size
                    ));
                }
                // A resource fixed by part of the symmetry group carries one
                // copy for every element in its stabilizer.  Keep that load
                // as a batch multiplicity on the quotient link.
                let load_multiplicity = translations.len() / orbit_size;
                Ok(make_link_runtime(
                    bandwidth_bps,
                    latency_ns,
                    path_kind,
                    load_multiplicity,
                ))
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(SymmetryQuotient {
            links,
            physical_link_to_orbit,
            representative_roots,
        })
    }

    fn translation_generators(&self) -> Result<Vec<Translation>> {
        let mut generators = Vec::new();
        if let Some(generator) = self.best_axis_generator(TranslationAxis::Host)? {
            generators.push(generator);
        }
        if let Some(generator) = self.best_axis_generator(TranslationAxis::LocalGpu)? {
            generators.push(generator);
        }
        Ok(generators)
    }

    fn best_axis_generator(&self, axis: TranslationAxis) -> Result<Option<Translation>> {
        let count = match axis {
            TranslationAxis::Host => self.host_count,
            TranslationAxis::LocalGpu => self.gpus_per_host,
        };
        for step in 1..count {
            let candidate = match axis {
                TranslationAxis::Host => Translation {
                    host: step,
                    local_gpu: 0,
                },
                TranslationAxis::LocalGpu => Translation {
                    host: 0,
                    local_gpu: step,
                },
            };
            if !self.is_topology_automorphism(candidate)? {
                continue;
            }
            return Ok(Some(candidate));
        }
        Ok(None)
    }

    fn is_topology_automorphism(&self, translation: Translation) -> Result<bool> {
        let Some(node_map) = self.translated_nodes(translation) else {
            return Ok(false);
        };
        for (key, bandwidth, latency, path_kind) in &self.links {
            let translated = LinkKey::new(node_map[key.src], node_map[key.dst]);
            let Some(translated_id) = self.link_ids.get(&translated).copied() else {
                return Ok(false);
            };
            let (_, mapped_bandwidth, mapped_latency, mapped_path_kind) = self.links[translated_id];
            if *bandwidth != mapped_bandwidth
                || *latency != mapped_latency
                || *path_kind != mapped_path_kind
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn generated_translations(&self, generators: &[Translation]) -> Vec<Translation> {
        let identity = Translation {
            host: 0,
            local_gpu: 0,
        };
        let mut translations = HashSet::from([identity]);
        let mut pending = vec![identity];
        while let Some(current) = pending.pop() {
            for generator in generators {
                let next = Translation {
                    host: (current.host + generator.host) % self.host_count,
                    local_gpu: (current.local_gpu + generator.local_gpu) % self.gpus_per_host,
                };
                if translations.insert(next) {
                    pending.push(next);
                }
            }
        }
        let mut translations = translations.into_iter().collect::<Vec<_>>();
        translations.sort_by_key(|translation| (translation.host, translation.local_gpu));
        translations
    }

    fn translated_nodes(&self, translation: Translation) -> Option<Vec<usize>> {
        let nic_permutation = self.nic_permutation(translation.local_gpu)?;
        let rail_permutation = match self.topology {
            TopologyKind::Multirail => nic_permutation.clone(),
            TopologyKind::Clos => self.leaf_permutation(translation.host)?,
        };
        let node_count = self
            .links
            .iter()
            .flat_map(|(key, ..)| [key.src, key.dst])
            .max()
            .map(|node| node + 1)
            .unwrap_or(0);
        let mut nodes = Vec::with_capacity(node_count);
        for node in 0..node_count {
            let translated = if node < self.gpu_count {
                self.translate_gpu(node, translation)
            } else if node < self.nic_base {
                let host = node - self.nvswitch_base;
                self.nvswitch_id((host + translation.host) % self.host_count)
            } else if node < self.rail_base {
                let offset = node - self.nic_base;
                let host = offset / self.nics_per_host;
                let nic = offset % self.nics_per_host;
                self.nic_id(
                    (host + translation.host) % self.host_count,
                    nic_permutation[nic],
                )
            } else if node < self.spine_base {
                let rail = node - self.rail_base;
                self.rail_id(rail_permutation[rail])
            } else {
                node
            };
            nodes.push(translated);
        }
        Some(nodes)
    }

    fn translate_gpu(&self, gpu: usize, translation: Translation) -> usize {
        let host = gpu / self.gpus_per_host;
        let local_gpu = gpu % self.gpus_per_host;
        ((host + translation.host) % self.host_count) * self.gpus_per_host
            + (local_gpu + translation.local_gpu) % self.gpus_per_host
    }

    fn nic_permutation(&self, local_shift: usize) -> Option<Vec<usize>> {
        let mut permutation = vec![None; self.nics_per_host];
        for local_gpu in 0..self.gpus_per_host {
            let source = self.nic_index_for_local_gpu(local_gpu);
            let destination =
                self.nic_index_for_local_gpu((local_gpu + local_shift) % self.gpus_per_host);
            match permutation[source] {
                Some(existing) if existing != destination => return None,
                _ => permutation[source] = Some(destination),
            }
        }
        let permutation = permutation.into_iter().collect::<Option<Vec<_>>>()?;
        if permutation.iter().copied().collect::<HashSet<_>>().len() != self.nics_per_host {
            return None;
        }
        Some(permutation)
    }

    fn leaf_permutation(&self, host_shift: usize) -> Option<Vec<usize>> {
        let mut permutation = vec![None; self.rail_count];
        for host in 0..self.host_count {
            let source = self.leaf_id_for_host(host) - self.rail_base;
            let destination =
                self.leaf_id_for_host((host + host_shift) % self.host_count) - self.rail_base;
            match permutation[source] {
                Some(existing) if existing != destination => return None,
                _ => permutation[source] = Some(destination),
            }
        }
        let permutation = permutation.into_iter().collect::<Option<Vec<_>>>()?;
        if permutation.iter().copied().collect::<HashSet<_>>().len() != self.rail_count {
            return None;
        }
        Some(permutation)
    }

    fn add_bidirectional(
        &mut self,
        a: usize,
        b: usize,
        bandwidth_bps: u64,
        latency_ns: u64,
        path_kind: LinkPathKind,
    ) {
        self.add_directed(a, b, bandwidth_bps, latency_ns, path_kind);
        self.add_directed(b, a, bandwidth_bps, latency_ns, path_kind);
    }

    fn add_directed(
        &mut self,
        src: usize,
        dst: usize,
        bandwidth_bps: u64,
        latency_ns: u64,
        path_kind: LinkPathKind,
    ) {
        let key = LinkKey::new(src, dst);
        if self.link_ids.contains_key(&key) {
            return;
        }
        let id = self.links.len();
        self.links.push((key, bandwidth_bps, latency_ns, path_kind));
        self.link_ids.insert(key, id);
    }

    fn nvswitch_id(&self, host: usize) -> usize {
        self.nvswitch_base + host
    }

    fn nic_id(&self, host: usize, local_gpu: usize) -> usize {
        self.nic_base + host * self.nics_per_host + local_gpu
    }

    fn rail_id(&self, local_gpu: usize) -> usize {
        self.rail_base + local_gpu
    }

    fn spine_id(&self, spine: usize) -> usize {
        self.spine_base + spine
    }

    fn nic_index_for_local_gpu(&self, local_gpu: usize) -> usize {
        local_gpu * self.nics_per_host / self.gpus_per_host
    }

    fn leaf_id_for_host_nic(&self, host: usize, nic_index: usize) -> usize {
        match self.topology {
            TopologyKind::Multirail => self.rail_id(nic_index),
            TopologyKind::Clos => self.leaf_id_for_host(host),
        }
    }

    fn leaf_id_for_host(&self, host: usize) -> usize {
        match self.topology {
            TopologyKind::Multirail => self.rail_id(host % self.nics_per_host),
            TopologyKind::Clos => {
                let hosts_per_leaf = (self.host_count + self.rail_count - 1) / self.rail_count;
                self.rail_id(host / hosts_per_leaf)
            }
        }
    }
}
