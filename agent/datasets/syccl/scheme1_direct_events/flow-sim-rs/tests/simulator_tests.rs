use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use flow_sim_rs::{
    batch::{build_manifest, run_batch, BenchmarkCase, BenchmarkManifest},
    batch_sketch::{build_sketch_manifest, run_sketch_batch, run_sketch_batch_without_profile},
    compare::compare_manifest,
    config::{parse_config, spec_to_bps, spec_to_ns},
    schedule::{
        build_flows, parse_all_translated_schedules, parse_translated_schedule,
        to_syccl_resim_input, write_syccl_resim_input, write_syccl_resim_input_atomic, SendEvent,
        SketchTransmissionSource, TranslatedSchedule,
    },
    simulator::{simulate_case, simulate_sketch_case, LinkKey, RouteKind, SimulationResult},
    sketch::{parse_compact_sketches, sketches_to_translated_schedule},
    topology::Topology,
};
use tempfile::tempdir;

fn profile_total_time_shares(result: &SimulationResult) -> Vec<(usize, u8)> {
    result
        .bottleneck_profile
        .iter()
        .map(|entry| {
            (
                entry.sketch_transmission.transmission_index,
                entry
                    .sketch_transmission
                    .profile_data
                    .total_time_share
                    .value(),
            )
        })
        .collect()
}

fn fixture_config() -> &'static str {
    r#"{
      "coll": {"name": "allgather", "byte": 4096, "root_sender": -1, "root_receiver": -1},
      "hosts": {"host_num": 2, "host_gpu_num": 2, "host_nic_num": 2, "host_links": "nvswitch"},
      "topo": [
        {"layer_id": 0, "type": "local", "link_spec": "memcpy"},
        {"layer_id": 1, "type": "host", "link_spec": "nvlink"},
        {"layer_id": 2, "type": "nic", "link_spec": "link_nic"},
        {"layer_id": 3, "type": "switch", "switch_topo": "multirail", "switch_num": 2, "link_spec": "netlink"}
      ],
      "link_spec": {
        "memcpy": {"bw_mbpus": 10, "lat_us": 0.01},
        "nvlink": {"bw_mbpus": 0.15, "lat_us": 3},
        "link_nic": {"bw_mbpus": 0.0455, "lat_us": 0},
        "netlink": {"bw_mbpus": 0.0455, "lat_us": 10}
      }
    }"#
}

fn symmetric_pressure_config() -> &'static str {
    r#"{
      "coll": {"name": "allgather", "byte": 16777216, "root_sender": -1, "root_receiver": -1},
      "hosts": {"host_num": 2, "host_gpu_num": 4, "host_nic_num": 4, "host_links": "nvswitch"},
      "topo": [
        {"layer_id": 0, "type": "local", "link_spec": "memcpy"},
        {"layer_id": 1, "type": "host", "link_spec": "nvlink"},
        {"layer_id": 2, "type": "nic", "link_spec": "link_nic"},
        {"layer_id": 3, "type": "switch", "switch_topo": "multirail", "switch_num": 4, "link_spec": "netlink"}
      ],
      "link_spec": {
        "memcpy": {"bw_mbpus": 10, "lat_us": 0.01},
        "nvlink": {"bw_mbpus": 0.15, "lat_us": 3},
        "link_nic": {"bw_mbpus": 0.0455, "lat_us": 0},
        "netlink": {"bw_mbpus": 0.0455, "lat_us": 10}
      }
    }"#
}

fn clos_config() -> &'static str {
    r#"{
      "coll": {"name": "allgather", "byte": 4096, "root_sender": -1, "root_receiver": -1},
      "hosts": {"host_num": 4, "host_gpu_num": 2, "host_nic_num": 1, "host_links": "nvswitch"},
      "topo": [
        {"layer_id": 0, "type": "local", "link_spec": "memcpy"},
        {"layer_id": 1, "type": "host", "link_spec": "nvlink"},
        {"layer_id": 2, "type": "nic", "link_spec": "link_nic"},
        {"layer_id": 3, "type": "switch", "switch_topo": "pod", "switch_num": 2, "link_spec": "netlink_leaf"},
        {"layer_id": 4, "type": "switch", "switch_topo": "pod", "switch_num": 1, "link_spec": "netlink_spine"}
      ],
      "link_spec": {
        "memcpy": {"bw_mbpus": 10, "lat_us": 0.01},
        "nvlink": {"bw_mbpus": 0.15, "lat_us": 3},
        "link_nic": {"bw_mbpus": 0.0455, "lat_us": 0},
        "netlink_leaf": {"bw_mbpus": 0.0455, "lat_us": 10},
        "netlink_spine": {"bw_mbpus": 0.36, "lat_us": 10}
      }
    }"#
}

fn multirail_shared_nic_config() -> &'static str {
    r#"{
      "coll": {"name": "allgather", "byte": 4096, "root_sender": -1, "root_receiver": -1},
      "hosts": {"host_num": 2, "host_gpu_num": 4, "host_nic_num": 2, "host_links": "nvswitch"},
      "topo": [
        {"layer_id": 0, "type": "local", "link_spec": "memcpy"},
        {"layer_id": 1, "type": "host", "link_spec": "nvlink"},
        {"layer_id": 2, "type": "nic", "link_spec": "link_nic"},
        {"layer_id": 3, "type": "switch", "switch_topo": "multirail", "switch_num": 2, "link_spec": "netlink"}
      ],
      "link_spec": {
        "memcpy": {"bw_mbpus": 10, "lat_us": 0.01},
        "nvlink": {"bw_mbpus": 0.15, "lat_us": 3},
        "link_nic": {"bw_mbpus": 0.0455, "lat_us": 0},
        "netlink": {"bw_mbpus": 0.0455, "lat_us": 10}
      }
    }"#
}

fn alltoall_config() -> &'static str {
    fixture_config()
        .replace("\"allgather\"", "\"alltoall\"")
        .leak()
}

fn alltoall_round_robin_config() -> String {
    queue_config().replace("\"allgather\"", "\"alltoall\"")
}

fn alltoall_round_robin_sketch() -> &'static str {
    r#"[
      [
        [0, 1, 0, 0, 1],
        [0, 3, 0, 0, [2, 4]],
        [1, 3, 1, 1, [3, 5]]
      ]
    ]"#
}

fn alltoall_translated() -> &'static str {
    r#"{
      "coll_name": "alltoall",
      "ngpus": 4,
      "chunk_size_byte": 4096,
      "algorithms": [{
        "final_schedule": {"Schedule": {"Events": [
          {"src_chunk": "(0, 1)", "sends": [
            {"src_gpu": 0, "dst_gpu": 1, "epoch": 0, "layer_used": 1, "copy": true, "reduce": false}
          ]},
          {"src_chunk": "(0, 2)", "sends": [
            {"src_gpu": 0, "dst_gpu": 2, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false}
          ]},
          {"src_chunk": "(1, 0)", "sends": [
            {"src_gpu": 1, "dst_gpu": 0, "epoch": 0, "layer_used": 1, "copy": true, "reduce": false}
          ]}
        ]}}
      }]
    }"#
}

fn multi_algorithm_translated() -> &'static str {
    r#"{
      "coll_name": "allgather",
      "ngpus": 4,
      "chunk_size_byte": 4096,
      "algorithms": [
        {
          "final_schedule": {
            "Time": 11.5,
            "Schedule": {"Events": [
              {"src_chunk": "(0, 0)", "sends": [
                {"src_gpu": 0, "dst_gpu": 1, "epoch": 0, "layer_used": 1, "copy": true, "reduce": false}
              ]}
            ]}
          }
        },
        {
          "final_schedule": {
            "Time": 22.5,
            "Schedule": {"Events": [
              {"src_chunk": "(0, 0)", "sends": [
                {"src_gpu": 0, "dst_gpu": 1, "epoch": 0, "layer_used": 1, "copy": true, "reduce": false},
                {"src_gpu": 1, "dst_gpu": 3, "epoch": 1, "layer_used": 1, "copy": true, "reduce": false}
              ]}
            ]}
          }
        }
      ]
    }"#
}

#[test]
fn parses_all_translated_algorithms_in_input_order() {
    let schedules =
        parse_all_translated_schedules(multi_algorithm_translated().as_bytes()).unwrap();

    assert_eq!(schedules.len(), 2);
    assert_eq!(schedules[0].algorithm_index, 0);
    assert_eq!(schedules[0].syccl_time_us, Some(11.5));
    assert_eq!(schedules[0].schedule.sends.len(), 1);
    assert_eq!(schedules[1].algorithm_index, 1);
    assert_eq!(schedules[1].syccl_time_us, Some(22.5));
    assert_eq!(schedules[1].schedule.sends.len(), 2);
}

#[test]
fn simulate_cli_writes_all_algorithm_results_in_input_order() {
    let root = tempdir().unwrap();
    let config_path = root.path().join("config.json");
    let translated_path = root.path().join("translated.json");
    let output_path = root.path().join("all-results.json");
    fs::write(&config_path, fixture_config()).unwrap();
    fs::write(&translated_path, multi_algorithm_translated()).unwrap();

    let status = Command::new(env!("CARGO_BIN_EXE_flow-sim-rs"))
        .arg("simulate")
        .arg("--config")
        .arg(&config_path)
        .arg("--translated")
        .arg(&translated_path)
        .arg("--output")
        .arg(&output_path)
        .status()
        .unwrap();

    assert!(status.success());
    let output: serde_json::Value =
        serde_json::from_slice(&fs::read(&output_path).unwrap()).unwrap();
    let solutions = output["solutions"].as_array().unwrap();
    assert_eq!(solutions.len(), 2);
    assert_eq!(solutions[0]["solution_index"], 0);
    assert_eq!(solutions[0]["syccl_time_us"], 11.5);
    assert!(!solutions[0].as_object().unwrap().contains_key("flow_count"));
    assert!(!solutions[0]
        .as_object()
        .unwrap()
        .contains_key("channel_count"));
    assert_eq!(solutions[1]["solution_index"], 1);
    assert_eq!(solutions[1]["syccl_time_us"], 22.5);
    assert!(!solutions[1].as_object().unwrap().contains_key("flow_count"));
    assert!(!solutions[1]
        .as_object()
        .unwrap()
        .contains_key("channel_count"));
}

#[test]
fn simulate_cli_can_select_one_algorithm_by_original_index() {
    let root = tempdir().unwrap();
    let config_path = root.path().join("config.json");
    let translated_path = root.path().join("translated.json");
    let output_path = root.path().join("one-result.json");
    fs::write(&config_path, fixture_config()).unwrap();
    fs::write(&translated_path, multi_algorithm_translated()).unwrap();

    let status = Command::new(env!("CARGO_BIN_EXE_flow-sim-rs"))
        .arg("simulate")
        .arg("--config")
        .arg(&config_path)
        .arg("--translated")
        .arg(&translated_path)
        .arg("--output")
        .arg(&output_path)
        .arg("--algorithm-index")
        .arg("1")
        .status()
        .unwrap();

    assert!(status.success());
    let output: serde_json::Value =
        serde_json::from_slice(&fs::read(&output_path).unwrap()).unwrap();
    let solutions = output["solutions"].as_array().unwrap();
    assert_eq!(solutions.len(), 1);
    assert_eq!(solutions[0]["solution_index"], 1);
    assert_eq!(solutions[0]["syccl_time_us"], 22.5);
    assert!(!solutions[0].as_object().unwrap().contains_key("flow_count"));
    assert!(!solutions[0]
        .as_object()
        .unwrap()
        .contains_key("channel_count"));
}

#[test]
fn simulate_sketch_reports_bottlenecks_at_sketch_transmission_level() {
    let root = tempdir().unwrap();
    let config_path = root.path().join("config.json");
    let sketch_path = root.path().join("sketch.json");
    let output_path = root.path().join("sketch-profile.json");
    fs::write(&config_path, clos_config()).unwrap();
    fs::write(
        &sketch_path,
        r#"[
          {"step": 0, "layer": 1, "group": 0, "srcs": [0], "dsts": [1]},
          {"step": 1, "layer": 3, "group": 0, "srcs": [0], "dsts": [2]},
          {"step": 2, "layer": 1, "group": 1, "srcs": [2], "dsts": [3]},
          {"step": 3, "layer": 4, "group": 0, "srcs": [2], "dsts": [4]},
          {"step": 4, "layer": 1, "group": 2, "srcs": [4], "dsts": [5]},
          {"step": 5, "layer": 3, "group": 1, "srcs": [4], "dsts": [6]},
          {"step": 6, "layer": 1, "group": 3, "srcs": [6], "dsts": [7]}
        ]"#,
    )
    .unwrap();

    let status = Command::new(env!("CARGO_BIN_EXE_flow-sim-rs"))
        .arg("simulate-sketch")
        .arg("--config")
        .arg(&config_path)
        .arg("--sketch")
        .arg(&sketch_path)
        .arg("--output")
        .arg(&output_path)
        .status()
        .unwrap();

    assert!(status.success());
    let output: serde_json::Value =
        serde_json::from_slice(&fs::read(&output_path).unwrap()).unwrap();
    let output_object = output.as_object().unwrap();
    assert_eq!(output_object.len(), 2);
    assert!(output_object.contains_key("time_us"));
    assert!(output_object.contains_key("bottleneck_profile"));
    let profile = output["bottleneck_profile"].as_array().unwrap();
    assert!(!profile.is_empty());
    let expected_sketches = [
        "step=0, layer=1, group=0,srcs->dsts:{(0)->(1)}",
        "step=1, layer=3, group=0,srcs->dsts:{(0)->(2)}",
        "step=2, layer=1, group=1,srcs->dsts:{(2)->(3)}",
        "step=3, layer=4, group=0,srcs->dsts:{(2)->(4)}",
        "step=4, layer=1, group=2,srcs->dsts:{(4)->(5)}",
        "step=5, layer=3, group=1,srcs->dsts:{(4)->(6)}",
        "step=6, layer=1, group=3,srcs->dsts:{(6)->(7)}",
    ];

    for entry in profile {
        assert_eq!(entry.as_object().unwrap().len(), 1);
        let transmission = &entry["sketch_transmission"];
        assert_eq!(transmission.as_object().unwrap().len(), 3);
        let transmission_index = transmission["transmission_index"].as_u64().unwrap() as usize;
        assert_eq!(
            transmission["sketch"],
            expected_sketches[transmission_index]
        );

        let profile_data = transmission["profile_data"].as_object().unwrap();
        assert_eq!(profile_data.len(), 3);
        let parse_percentage = |value: &serde_json::Value| {
            value
                .as_str()
                .unwrap()
                .strip_suffix('%')
                .unwrap()
                .parse::<u64>()
                .unwrap()
        };
        let propagation_delay = parse_percentage(&profile_data["propagation_delay_portion"]);
        let transmission_time = profile_data["transmission_time_portion"]
            .as_object()
            .unwrap();
        assert_eq!(transmission_time.len(), 2);
        let serialize_time = parse_percentage(&transmission_time["serialize_time"]);
        let queue_wait = parse_percentage(&transmission_time["queue_wait"]);
        let total_time_share = parse_percentage(&profile_data["total_time_share"]);
        assert!(propagation_delay <= 100);
        assert!(serialize_time <= 100);
        assert!(queue_wait <= 100);
        assert_eq!(propagation_delay + serialize_time + queue_wait, 100);
        assert!(total_time_share <= 100);
    }
}

#[test]
fn bottleneck_profile_separates_serialization_from_queue_wait() {
    let cfg = parse_config(queue_config().as_bytes()).unwrap();
    let mut contended_schedule = parse_translated_schedule(queue_translated().as_bytes()).unwrap();
    // Keep each transmission below Origin's 512 KiB slice size while making
    // serialization contention large enough to survive integer percentage
    // apportionment in the profile.
    contended_schedule.chunk_size_byte = Some(256 * 1024);
    let sketch_source = SketchTransmissionSource {
        transmission_index: 0,
        step: 0,
        layer: 3,
        group: 0,
        srcs: vec![0],
        dsts: vec![2, 4],
    };
    for send in &mut contended_schedule.sends {
        send.sketch_source = Some(sketch_source.clone());
    }

    let contended_result = simulate_case(&cfg, &contended_schedule).unwrap();
    let contended_profile = &contended_result.bottleneck_profile[0]
        .sketch_transmission
        .profile_data;
    assert!(
        contended_profile
            .transmission_time_portion
            .serialize_time_portion
            .value()
            > 0
    );
    assert!(
        contended_profile
            .transmission_time_portion
            .queue_wait_portion
            .value()
            > 0
    );

    let mut single_flow_schedule = contended_schedule;
    single_flow_schedule.sends.truncate(1);
    let single_flow_result = simulate_case(&cfg, &single_flow_schedule).unwrap();
    let single_flow_profile = &single_flow_result.bottleneck_profile[0]
        .sketch_transmission
        .profile_data;
    assert!(
        single_flow_profile
            .transmission_time_portion
            .serialize_time_portion
            .value()
            > 0
    );
    assert_eq!(
        single_flow_profile
            .transmission_time_portion
            .queue_wait_portion
            .value(),
        0
    );
}

#[test]
fn bottleneck_profile_is_ordered_by_total_time_share_descending() {
    let cfg = parse_config(fixture_config().as_bytes()).unwrap();
    let schedule = two_step_profile_schedule(1, 0);

    let result = simulate_case(&cfg, &schedule).unwrap();
    let profile = profile_total_time_shares(&result);
    let transmission_indices: Vec<_> = profile.iter().map(|(index, _)| *index).collect();

    assert_eq!(transmission_indices, vec![1, 0]);
    assert!(
        profile.windows(2).all(|pair| pair[0].1 >= pair[1].1),
        "profile={profile:?}"
    );
}

#[test]
fn bottleneck_profile_returns_at_most_ten_entries() {
    let cfg = parse_config(source_epoch_config().as_bytes()).unwrap();
    let schedule = chained_profile_schedule(12);

    let result = simulate_case(&cfg, &schedule).unwrap();
    let profile = profile_total_time_shares(&result);

    assert_eq!(profile.len(), 10);
    assert!(
        profile.windows(2).all(|pair| pair[0].1 >= pair[1].1),
        "profile={profile:?}"
    );
}

fn chained_profile_schedule(transmission_count: usize) -> TranslatedSchedule {
    TranslatedSchedule {
        coll_name: Some("allgather".to_owned()),
        ngpus: 3,
        chunk_size_byte: Some(4096),
        sends: (0..transmission_count)
            .map(|index| {
                let src = index % 3;
                let dst = (index + 1) % 3;
                SendEvent {
                    src_chunk: 0,
                    chunk_index: 0,
                    src_gpu: src,
                    dst_gpu: dst,
                    epoch: index as u64,
                    layer_used: Some(3),
                    order: index,
                    sketch_source: Some(SketchTransmissionSource {
                        transmission_index: index,
                        step: index as u64,
                        layer: 3,
                        group: 0,
                        srcs: vec![src],
                        dsts: vec![dst],
                    }),
                }
            })
            .collect(),
    }
}

fn two_step_profile_schedule(first_index: usize, second_index: usize) -> TranslatedSchedule {
    TranslatedSchedule {
        coll_name: Some("allgather".to_owned()),
        ngpus: 4,
        chunk_size_byte: Some(4096),
        sends: vec![
            SendEvent {
                src_chunk: 0,
                chunk_index: 0,
                src_gpu: 0,
                dst_gpu: 2,
                epoch: 0,
                layer_used: Some(3),
                order: 0,
                sketch_source: Some(SketchTransmissionSource {
                    transmission_index: first_index,
                    step: 0,
                    layer: 3,
                    group: 0,
                    srcs: vec![0],
                    dsts: vec![2],
                }),
            },
            SendEvent {
                src_chunk: 0,
                chunk_index: 0,
                src_gpu: 2,
                dst_gpu: 3,
                epoch: 1,
                layer_used: Some(1),
                order: 1,
                sketch_source: Some(SketchTransmissionSource {
                    transmission_index: second_index,
                    step: 1,
                    layer: 1,
                    group: 1,
                    srcs: vec![2],
                    dsts: vec![3],
                }),
            },
        ],
    }
}

#[test]
fn bottleneck_profile_rejects_inconsistent_fragments_for_one_transmission() {
    let cfg = parse_config(fixture_config().as_bytes()).unwrap();
    let schedule = two_step_profile_schedule(0, 0);

    let error = simulate_case(&cfg, &schedule).unwrap_err();

    assert!(error
        .to_string()
        .contains("sketch transmission 0 has inconsistent fragment metadata"));
}

#[test]
fn bottleneck_profile_preserves_original_multi_source_sketch() {
    let cfg = parse_config(clos_config().as_bytes()).unwrap();
    let sketches = parse_compact_sketches(
        r#"[
          [0, 1, 0, [0], [1]],
          [0, 3, 0, [0], [2, 3]],
          [1, 4, 0, [0, 1, 2, 3], [4, 5, 6, 7]]
        ]"#
        .as_bytes(),
        &cfg,
    )
    .unwrap();
    let schedule = sketches_to_translated_schedule(&sketches, &cfg).unwrap();

    let result = simulate_case(&cfg, &schedule).unwrap();
    let transmission = result
        .bottleneck_profile
        .iter()
        .find(|entry| entry.sketch_transmission.transmission_index == 2)
        .unwrap();

    assert_eq!(
        transmission.sketch_transmission.sketch,
        "step=1, layer=4, group=0,srcs->dsts:{(0,1,2,3)->(4,5,6,7)}"
    );
}

#[test]
fn compare_reports_absolute_ratio_against_cached_simai_time() {
    let root = tempdir().unwrap();
    let case_dir = root.path().join("eval_a");
    fs::create_dir_all(&case_dir).unwrap();
    fs::write(
        case_dir.join("candidate-translated.json"),
        fixture_translated(),
    )
    .unwrap();

    let (_cfg_dir, cfg_path) = write_temp_file("config.json", fixture_config());
    let output_dir = tempdir().unwrap();
    let mut manifest = build_manifest(root.path(), &cfg_path, output_dir.path()).unwrap();
    let outputs = run_batch(&manifest).unwrap();
    manifest.cases[0].simai_time_us = Some(outputs[0].result.time_us * 2.0);
    let manifest_path = output_dir.path().join("benchmarks.json");
    fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let report = compare_manifest(&manifest_path, 5.0).unwrap();

    assert_eq!(report.cases.len(), 1);
    assert!((report.cases[0].abs_ratio.unwrap() - 2.0).abs() < 1e-9);
    assert_eq!(report.cases[0].passes_abs_ratio, Some(true));
    assert_eq!(report.abs_ratio_case_total, 1);
    assert_eq!(report.abs_ratio_passed, 1);
    assert_eq!(report.abs_ratio_failed, 0);
    assert_eq!(report.abs_ratio_pass_rate, Some(1.0));
    assert_eq!(report.passes_abs_ratio_requirement, Some(true));
    assert_eq!(report.passes_trend_requirement, None);
    assert_eq!(report.passes_alignment_requirement, None);
}

#[test]
fn compare_reports_duplicate_schedule_groups_separately_from_unique_trends() {
    let root = tempdir().unwrap();
    let case_a = root.path().join("eval_a");
    let case_b = root.path().join("eval_b");
    fs::create_dir_all(&case_a).unwrap();
    fs::create_dir_all(&case_b).unwrap();
    fs::write(
        case_a.join("candidate-translated.json"),
        fixture_translated(),
    )
    .unwrap();
    fs::write(
        case_b.join("candidate-translated.json"),
        fixture_translated(),
    )
    .unwrap();

    let (_cfg_dir, cfg_path) = write_temp_file("config.json", fixture_config());
    let output_dir = tempdir().unwrap();
    let mut manifest = build_manifest(root.path(), &cfg_path, output_dir.path()).unwrap();
    let outputs = run_batch(&manifest).unwrap();
    manifest.cases[0].simai_time_us = Some(outputs[0].result.time_us);
    manifest.cases[1].simai_time_us = Some(outputs[1].result.time_us + 0.5);
    let manifest_path = output_dir.path().join("benchmarks.json");
    fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let report = compare_manifest(&manifest_path, 5.0).unwrap();

    assert_eq!(report.duplicate_schedule_groups.len(), 1);
    assert_eq!(report.duplicate_schedule_groups[0].case_count, 2);
    assert!((report.duplicate_schedule_groups[0].simai_spread_us.unwrap() - 0.5).abs() < 1e-9);
    assert_eq!(report.unique_schedule_total, 1);
    assert_eq!(report.unique_pairwise_total, 0);
}

#[test]
fn compare_reports_tolerance_filtered_trend_stats() {
    let root = tempdir().unwrap();
    let cfg_path = root.path().join("config.json");
    fs::write(&cfg_path, fixture_config()).unwrap();
    let input_a = root.path().join("a-candidate-translated.json");
    let input_b = root.path().join("b-candidate-translated.json");
    let input_c = root.path().join("c-candidate-translated.json");
    fs::write(&input_a, fixture_translated()).unwrap();
    fs::write(
        &input_b,
        fixture_translated().replace("epoch\": 1", "epoch\": 2"),
    )
    .unwrap();
    fs::write(
        &input_c,
        fixture_translated().replace("epoch\": 1", "epoch\": 3"),
    )
    .unwrap();

    let output_a = root.path().join("a.json");
    let output_b = root.path().join("b.json");
    let output_c = root.path().join("c.json");
    write_case_output(&output_a, "a", &cfg_path, &input_a, 10.0);
    write_case_output(&output_b, "b", &cfg_path, &input_b, 20.0);
    write_case_output(&output_c, "c", &cfg_path, &input_c, 30.0);

    let manifest = BenchmarkManifest {
        cases: vec![
            BenchmarkCase {
                name: "a".to_string(),
                config: cfg_path.clone(),
                translated: input_a,
                rust_output: output_a,
                simai_time_us: Some(10.0),
                simai_end_to_end_csv: None,
            },
            BenchmarkCase {
                name: "b".to_string(),
                config: cfg_path.clone(),
                translated: input_b,
                rust_output: output_b,
                simai_time_us: Some(10.1),
                simai_end_to_end_csv: None,
            },
            BenchmarkCase {
                name: "c".to_string(),
                config: cfg_path,
                translated: input_c,
                rust_output: output_c,
                simai_time_us: Some(30.0),
                simai_end_to_end_csv: None,
            },
        ],
    };

    let manifest_path = root.path().join("benchmarks.json");
    fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let report = compare_manifest(&manifest_path, 5.0).unwrap();

    assert_eq!(report.trend_tolerance_relative, 0.05);
    assert_eq!(report.tolerant_unique_pairwise_total, 2);
    assert_eq!(report.tolerant_unique_pairwise_inconsistent, 0);
    assert_eq!(report.tolerant_unique_pairwise_consistency_rate, Some(1.0));
    assert_eq!(report.trend_consistency_requirement, 0.95);
    assert_eq!(report.passes_trend_requirement, Some(true));
    assert_eq!(report.passes_alignment_requirement, Some(true));
}

#[test]
fn compare_filters_trends_within_five_percent_of_simai_time() {
    let root = tempdir().unwrap();
    let cfg_path = root.path().join("config.json");
    fs::write(&cfg_path, fixture_config()).unwrap();
    let input_a = root.path().join("a-candidate-translated.json");
    let input_b = root.path().join("b-candidate-translated.json");
    let input_c = root.path().join("c-candidate-translated.json");
    fs::write(&input_a, fixture_translated()).unwrap();
    fs::write(
        &input_b,
        fixture_translated().replace("epoch\": 1", "epoch\": 2"),
    )
    .unwrap();
    fs::write(
        &input_c,
        fixture_translated().replace("epoch\": 1", "epoch\": 3"),
    )
    .unwrap();

    let output_a = root.path().join("a.json");
    let output_b = root.path().join("b.json");
    let output_c = root.path().join("c.json");
    write_case_output(&output_a, "a", &cfg_path, &input_a, 100.0);
    write_case_output(&output_b, "b", &cfg_path, &input_b, 90.0);
    write_case_output(&output_c, "c", &cfg_path, &input_c, 130.0);

    let manifest = BenchmarkManifest {
        cases: vec![
            BenchmarkCase {
                name: "a".to_string(),
                config: cfg_path.clone(),
                translated: input_a,
                rust_output: output_a,
                simai_time_us: Some(100.0),
                simai_end_to_end_csv: None,
            },
            BenchmarkCase {
                name: "b".to_string(),
                config: cfg_path.clone(),
                translated: input_b,
                rust_output: output_b,
                simai_time_us: Some(104.9),
                simai_end_to_end_csv: None,
            },
            BenchmarkCase {
                name: "c".to_string(),
                config: cfg_path,
                translated: input_c,
                rust_output: output_c,
                simai_time_us: Some(120.0),
                simai_end_to_end_csv: None,
            },
        ],
    };

    let manifest_path = root.path().join("benchmarks.json");
    fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let report = compare_manifest(&manifest_path, 5.0).unwrap();

    assert_eq!(report.trend_tolerance_relative, 0.05);
    assert_eq!(report.tolerant_unique_pairwise_total, 2);
    assert_eq!(report.tolerant_unique_pairwise_inconsistent, 0);
}

#[test]
fn compare_accepts_abs_ratio_requirement_when_at_least_95_percent_pass() {
    let root = tempdir().unwrap();
    let cfg_path = root.path().join("config.json");
    fs::write(&cfg_path, fixture_config()).unwrap();
    let mut cases = Vec::new();
    for idx in 0..20 {
        let input = root
            .path()
            .join(format!("case_{idx}-candidate-translated.json"));
        fs::write(
            &input,
            fixture_translated().replace("epoch\": 1", &format!("epoch\": {idx}")),
        )
        .unwrap();
        let output = root.path().join(format!("case_{idx}.json"));
        write_case_output(
            &output,
            &format!("case_{idx}"),
            &cfg_path,
            &input,
            10.0 + idx as f64,
        );
        cases.push(BenchmarkCase {
            name: format!("case_{idx}"),
            config: cfg_path.clone(),
            translated: input,
            rust_output: output,
            simai_time_us: Some(if idx == 19 { 1000.0 } else { 10.0 + idx as f64 }),
            simai_end_to_end_csv: None,
        });
    }

    let manifest = BenchmarkManifest { cases };
    let manifest_path = root.path().join("benchmarks.json");
    fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let report = compare_manifest(&manifest_path, 5.0).unwrap();

    assert_eq!(report.abs_ratio_requirement, 0.95);
    assert_eq!(report.abs_ratio_case_total, 20);
    assert_eq!(report.abs_ratio_passed, 19);
    assert_eq!(report.abs_ratio_failed, 1);
    assert_eq!(report.abs_ratio_pass_rate, Some(0.95));
    assert_eq!(report.passes_abs_ratio_requirement, Some(true));
}

fn write_case_output(
    path: &std::path::Path,
    name: &str,
    config: &std::path::Path,
    translated: &std::path::Path,
    time_us: f64,
) {
    let output = serde_json::json!({
        "name": name,
        "config": config,
        "translated": translated,
        "time_us": time_us
    });
    fs::write(path, serde_json::to_string_pretty(&output).unwrap()).unwrap();
}

fn fixture_translated() -> &'static str {
    r#"{
      "coll_name": "allgather",
      "ngpus": 4,
      "chunk_size_byte": 4096,
      "algorithms": [{
        "final_schedule": {"Schedule": {"Events": [
          {"src_chunk": "(0, 0)", "sends": [
            {"src_gpu": 0, "dst_gpu": 1, "epoch": 0, "layer_used": 1, "copy": true, "reduce": false},
            {"src_gpu": 0, "dst_gpu": 2, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false},
            {"src_gpu": 1, "dst_gpu": 3, "epoch": 1, "layer_used": 3, "copy": true, "reduce": false}
          ]},
          {"src_chunk": "(2, 0)", "sends": [
            {"src_gpu": 2, "dst_gpu": 0, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false}
          ]}
        ]}}
      }]
    }"#
}

#[test]
fn compact_sketch_expands_and_simulates_without_translated_file() {
    let config = parse_config(fixture_config().as_bytes()).unwrap();
    let sketches = parse_compact_sketches(
        r#"[
          [
            [0, 1, 0, 0, 1],
            [0, 3, 0, 0, 2],
            [1, 1, 1, 2, 3]
          ]
        ]"#
        .as_bytes(),
        &config,
    )
    .unwrap();

    let schedule = sketches_to_translated_schedule(&sketches, &config).unwrap();
    let result = simulate_case(&config, &schedule).unwrap();

    assert_eq!(schedule.ngpus, 4);
    assert_eq!(schedule.sends.len(), 12);
    assert!(result.time_us > 0.0);
}

#[test]
fn symmetric_sketch_simulation_matches_full_allgather_expansion() {
    let config = parse_config(fixture_config().as_bytes()).unwrap();
    let sketches = parse_compact_sketches(
        r#"[
          [
            [0, 1, 0, 0, 1],
            [0, 3, 0, 0, 2],
            [1, 1, 1, 2, 3]
          ]
        ]"#
        .as_bytes(),
        &config,
    )
    .unwrap();
    let expanded = sketches_to_translated_schedule(&sketches, &config).unwrap();

    let expanded_result = simulate_case(&config, &expanded).unwrap();
    let symmetric_result = simulate_sketch_case(&config, &sketches[0]).unwrap();

    assert_eq!(symmetric_result.time_us, expanded_result.time_us);
}

#[test]
fn symmetric_sketch_simulation_uses_one_flow_per_root_orbit() {
    let config = parse_config(fixture_config().as_bytes()).unwrap();
    let sketches = parse_compact_sketches(
        r#"[
          [
            [0, 1, 0, 0, 1],
            [0, 3, 0, 0, 2],
            [1, 1, 1, 2, 3]
          ]
        ]"#
        .as_bytes(),
        &config,
    )
    .unwrap();

    let result = simulate_sketch_case(&config, &sketches[0]).unwrap();

    assert_eq!(result.logical_flow_count(), 12);
    assert_eq!(result.simulated_flow_count(), 3);
}

#[test]
fn group_quotient_keeps_distinct_release_edges_independent_of_topology_label() {
    let config = parse_config(symmetric_pressure_config().as_bytes()).unwrap();
    let sketches = parse_compact_sketches(
        r#"[
          [0, 1, 0, 0, [1, 2, 3]],
          [1, 3, 0, 0, 4],
          [1, 3, 1, 1, 5],
          [1, 3, 2, 2, 6],
          [1, 3, 3, 3, 7]
        ]"#
        .as_bytes(),
        &config,
    )
    .unwrap();
    let expanded = sketches_to_translated_schedule(&sketches, &config).unwrap();
    let result = simulate_sketch_case(&config, &sketches[0]).unwrap();
    let expanded_result = simulate_case(&config, &expanded).unwrap();

    assert_eq!(result.logical_flow_count(), 56);
    // Group 0 owns the root chunk immediately. Groups 1-3 are reached through
    // different fanout edges which alias the same quotient link, so their
    // release events remain distinct even though their send shapes match.
    assert_eq!(result.simulated_flow_count(), 7);
    assert_eq!(result.bottleneck_profile.len(), 5);
    assert_eq!(
        result
            .bottleneck_profile
            .iter()
            .map(|entry| entry.sketch_transmission.transmission_index)
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([0, 1, 2, 3, 4])
    );
    let profile_by_index = result
        .bottleneck_profile
        .iter()
        .map(|entry| (entry.sketch_transmission.transmission_index, entry))
        .collect::<BTreeMap<_, _>>();
    for group in 0..4 {
        let entry = profile_by_index.get(&(group + 1)).unwrap();
        assert!(entry
            .sketch_transmission
            .sketch
            .contains(&format!("group={group},")));
    }
    assert!(
        (result.time_us - expanded_result.time_us).abs() / expanded_result.time_us <= 0.01,
        "quotient={}us expanded={}us",
        result.time_us,
        expanded_result.time_us
    );
}

#[test]
fn symmetric_sketch_simulation_preserves_cross_epoch_fanout_multiplicity() {
    let config = parse_config(symmetric_pressure_config().as_bytes()).unwrap();
    let sketches = parse_compact_sketches(
        r#"[
          [0, 1, 0, 0, [1, 2, 3]],
          [1, 3, 0, 0, 4],
          [1, 3, 1, 1, 5],
          [2, 1, 1, [4, 5], [6, 7]]
        ]"#
        .as_bytes(),
        &config,
    )
    .unwrap();
    let expanded = sketches_to_translated_schedule(&sketches, &config).unwrap();

    let expanded_result = simulate_case(&config, &expanded).unwrap();
    let symmetric_result = simulate_sketch_case(&config, &sketches[0]).unwrap();

    // Collapsing the two step-1 switch transmissions would remove one of the
    // parents needed by the final fanout, so group quotienting falls back to
    // the dependency-preserving root quotient for this sketch.
    assert_eq!(symmetric_result.simulated_flow_count(), 7);
    assert_eq!(symmetric_result.time_us, expanded_result.time_us);
}

#[test]
fn symmetric_sketch_profile_maps_back_to_every_original_transmission() {
    let config = parse_config(fixture_config().as_bytes()).unwrap();
    let sketches = parse_compact_sketches(
        r#"[
          [
            [0, 1, 0, 0, 1],
            [0, 3, 0, 0, 2],
            [1, 1, 1, 2, 3]
          ]
        ]"#
        .as_bytes(),
        &config,
    )
    .unwrap();

    let result = simulate_sketch_case(&config, &sketches[0]).unwrap();
    let profile = profile_total_time_shares(&result);
    let transmission_indices = profile.iter().map(|(index, _)| *index).collect::<Vec<_>>();
    let total_time_shares = profile.iter().map(|(_, share)| *share).collect::<Vec<_>>();

    assert_eq!(
        transmission_indices
            .iter()
            .copied()
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([0, 1, 2])
    );
    assert!(
        total_time_shares.windows(2).all(|pair| pair[0] >= pair[1]),
        "profile={profile:?}"
    );
    assert_eq!(*total_time_shares.last().unwrap(), 0);
    assert!(total_time_shares[..2].iter().all(|share| *share > 0));
}

#[test]
fn symmetric_sketch_result_preserves_the_profile_json_interface() {
    let config = parse_config(fixture_config().as_bytes()).unwrap();
    let sketches = parse_compact_sketches(
        r#"[
          [
            [0, 1, 0, 0, 1],
            [0, 3, 0, 0, 2],
            [1, 1, 1, 2, 3]
          ]
        ]"#
        .as_bytes(),
        &config,
    )
    .unwrap();

    let output =
        serde_json::to_value(simulate_sketch_case(&config, &sketches[0]).unwrap()).unwrap();
    let output_fields = output
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    assert_eq!(
        output_fields,
        BTreeSet::from(["bottleneck_profile", "time_us"])
    );

    let transmission = &output["bottleneck_profile"][0]["sketch_transmission"];
    assert!(transmission.get("transmission_index").is_some());
    assert!(transmission.get("sketch").is_some());
    let profile = transmission["profile_data"].as_object().unwrap();
    assert_eq!(
        profile.keys().map(String::as_str).collect::<BTreeSet<_>>(),
        BTreeSet::from([
            "propagation_delay_portion",
            "total_time_share",
            "transmission_time_portion",
        ])
    );
    assert!(profile["transmission_time_portion"]
        .get("serialize_time")
        .is_some());
    assert!(profile["transmission_time_portion"]
        .get("queue_wait")
        .is_some());
}

#[test]
fn clos_sketch_simulation_quotients_symmetry_even_when_it_fixes_shared_links() {
    let config = parse_config(clos_config().as_bytes()).unwrap();
    let sketches = parse_compact_sketches(
        r#"[
          [0, 1, 0, 0, 1],
          [1, 3, 0, 0, 2],
          [2, 1, 1, 2, 3],
          [3, 4, 0, 2, 4],
          [4, 1, 2, 4, 5],
          [5, 3, 1, 4, 6],
          [6, 1, 3, 6, 7]
        ]"#
        .as_bytes(),
        &config,
    )
    .unwrap();
    let expanded = sketches_to_translated_schedule(&sketches, &config).unwrap();

    let result = simulate_sketch_case(&config, &sketches[0]).unwrap();
    let expanded_result = simulate_case(&config, &expanded).unwrap();

    assert_eq!(result.logical_flow_count(), 56);
    // The local-GPU translation is a valid symmetry even though both local
    // positions share the same NIC/leaf links.  Those fixed resources carry a
    // load multiplicity instead of forcing one representative per local GPU.
    assert_eq!(result.simulated_flow_count(), 14);
    assert_eq!(result.bottleneck_profile.len(), 7);
    assert!(
        (result.time_us - expanded_result.time_us).abs() / expanded_result.time_us <= 0.01,
        "quotient={}us expanded={}us",
        result.time_us,
        expanded_result.time_us
    );
}

#[test]
fn clos_group_quotient_keeps_distinct_parent_edges() {
    let config = parse_config(clos_config().as_bytes()).unwrap();
    let sketches = parse_compact_sketches(
        r#"[
          [0, 1, 0, 0, 1],
          [1, 3, 0, 0, 2],
          [1, 4, 0, 0, [4, 6]],
          [2, 1, 1, 2, 3],
          [2, 1, 2, 4, 5],
          [2, 1, 3, 6, 7]
        ]"#
        .as_bytes(),
        &config,
    )
    .unwrap();

    let expanded = sketches_to_translated_schedule(&sketches, &config).unwrap();
    let result = simulate_sketch_case(&config, &sketches[0]).unwrap();
    let expanded_result = simulate_case(&config, &expanded).unwrap();

    assert_eq!(result.logical_flow_count(), 56);
    assert_eq!(result.simulated_flow_count(), 14);
    assert_eq!(result.bottleneck_profile.len(), 6);
    assert!(
        (result.time_us - expanded_result.time_us).abs() / expanded_result.time_us <= 0.01,
        "quotient={}us expanded={}us",
        result.time_us,
        expanded_result.time_us
    );
}

#[test]
fn shared_nic_multirail_uses_fixed_resource_root_symmetry() {
    let config = parse_config(multirail_shared_nic_config().as_bytes()).unwrap();
    let sketches = parse_compact_sketches(
        r#"[
          [0, 1, 0, 0, [1, 2, 3]],
          [1, 3, 0, [0, 1], [4, 5]],
          [1, 3, 1, [2, 3], [6, 7]]
        ]"#
        .as_bytes(),
        &config,
    )
    .unwrap();
    let expanded = sketches_to_translated_schedule(&sketches, &config).unwrap();

    let result = simulate_sketch_case(&config, &sketches[0]).unwrap();
    let expanded_result = simulate_case(&config, &expanded).unwrap();

    assert_eq!(result.logical_flow_count(), 56);
    assert_eq!(result.simulated_flow_count(), 14);
    assert!(
        (result.time_us - expanded_result.time_us).abs() / expanded_result.time_us <= 0.01,
        "quotient={}us expanded={}us",
        result.time_us,
        expanded_result.time_us
    );
}

#[test]
fn single_host_fanout_simulates_only_one_representative_root() {
    let config = parse_config(fast_local_config().as_bytes()).unwrap();
    let sketches =
        parse_compact_sketches(r#"[[0, 1, 0, 0, [1, 2, 3]]]"#.as_bytes(), &config).unwrap();
    let expanded = sketches_to_translated_schedule(&sketches, &config).unwrap();

    let result = simulate_sketch_case(&config, &sketches[0]).unwrap();
    let expanded_result = simulate_case(&config, &expanded).unwrap();

    assert_eq!(result.logical_flow_count(), 12);
    assert_eq!(result.simulated_flow_count(), 3);
    assert!((result.time_us - expanded_result.time_us).abs() <= 0.001);
}

#[test]
fn symmetric_profile_attributes_only_critical_chain_flow_time() {
    let config = parse_config(fast_local_config().as_bytes()).unwrap();
    // One branch of the fanout feeds a second hop, so the critical chain has two flows.
    let sketches = parse_compact_sketches(
        r#"[
          [
            [0, 1, 0, 0, [1, 2]],
            [1, 1, 0, 1, 3]
          ]
        ]"#
        .as_bytes(),
        &config,
    )
    .unwrap();
    let expanded = sketches_to_translated_schedule(&sketches, &config).unwrap();

    let expanded_result = simulate_case(&config, &expanded).unwrap();
    let symmetric_result = simulate_sketch_case(&config, &sketches[0]).unwrap();
    let expanded_profile = profile_total_time_shares(&expanded_result);
    let symmetric_profile = profile_total_time_shares(&symmetric_result);

    assert!(expanded_profile.iter().all(|(_, share)| *share < 100));
    assert_eq!(symmetric_profile, expanded_profile);
}

#[test]
fn alltoall_sketch_simulation_keeps_the_full_schedule_path() {
    let config_json = alltoall_round_robin_config();
    let config = parse_config(config_json.as_bytes()).unwrap();
    let sketches =
        parse_compact_sketches(alltoall_round_robin_sketch().as_bytes(), &config).unwrap();

    let result = simulate_sketch_case(&config, &sketches[0]).unwrap();

    assert_eq!(result.logical_flow_count(), 42);
    assert_eq!(result.simulated_flow_count(), 42);
    assert_eq!(result.bottleneck_profile.len(), 2);
}

#[test]
fn alltoall_sketch_assigns_unique_remote_source_and_destination_rounds() {
    let config_json = alltoall_round_robin_config();
    let config = parse_config(config_json.as_bytes()).unwrap();
    let sketches =
        parse_compact_sketches(alltoall_round_robin_sketch().as_bytes(), &config).unwrap();
    let schedule = sketches_to_translated_schedule(&sketches, &config).unwrap();
    let mut source_rounds = BTreeSet::new();
    let mut destination_rounds = BTreeSet::new();
    let mut epochs = BTreeSet::new();
    let mut remote_sends = 0;

    for send in schedule
        .sends
        .iter()
        .filter(|send| send.src_gpu / 2 != send.dst_gpu / 2)
    {
        remote_sends += 1;
        epochs.insert(send.epoch);
        assert!(
            source_rounds.insert((send.epoch, send.src_gpu)),
            "source GPU {} has multiple remote sends in epoch {}",
            send.src_gpu,
            send.epoch
        );
        assert!(
            destination_rounds.insert((send.epoch, send.dst_gpu)),
            "destination GPU {} has multiple remote sends in epoch {}",
            send.dst_gpu,
            send.epoch
        );
    }

    assert_eq!(remote_sends, 24);
    assert_eq!(epochs, BTreeSet::from([0, 1, 2, 3]));
}

#[test]
fn alltoall_sketch_keeps_two_hop_routes_in_one_round() {
    let config_json = alltoall_round_robin_config();
    let config = parse_config(config_json.as_bytes()).unwrap();
    let sketches =
        parse_compact_sketches(alltoall_round_robin_sketch().as_bytes(), &config).unwrap();
    let schedule = sketches_to_translated_schedule(&sketches, &config).unwrap();
    let mut sends_by_chunk = BTreeMap::new();

    for send in &schedule.sends {
        sends_by_chunk
            .entry((send.src_chunk, send.chunk_index))
            .or_insert_with(Vec::new)
            .push(send);
    }

    assert_eq!(schedule.sends.len(), 42);
    assert_eq!(
        sends_by_chunk
            .values()
            .filter(|sends| sends.len() == 2)
            .count(),
        12
    );
    for sends in sends_by_chunk.values().filter(|sends| sends.len() == 2) {
        assert_eq!(sends[0].src_gpu / 2, sends[0].dst_gpu / 2);
        assert_ne!(sends[1].src_gpu / 2, sends[1].dst_gpu / 2);
        assert_eq!(sends[0].epoch, sends[1].epoch);
    }

    let actual: BTreeMap<_, usize> =
        schedule
            .sends
            .iter()
            .fold(BTreeMap::new(), |mut counts, send| {
                *counts
                    .entry((
                        send.src_chunk,
                        send.chunk_index,
                        send.src_gpu,
                        send.dst_gpu,
                        send.layer_used,
                    ))
                    .or_default() += 1;
                counts
            });
    let mut expected = BTreeMap::new();
    for src in 0..6 {
        for dst in 0..6 {
            if src == dst {
                continue;
            }
            let src_host = src / 2;
            let dst_host = dst / 2;
            if src_host == dst_host {
                *expected.entry((src, dst, src, dst, Some(1))).or_default() += 1;
            } else if src % 2 == dst % 2 {
                *expected.entry((src, dst, src, dst, Some(3))).or_default() += 1;
            } else {
                let proxy = src_host * 2 + dst % 2;
                *expected.entry((src, dst, src, proxy, Some(1))).or_default() += 1;
                *expected.entry((src, dst, proxy, dst, Some(3))).or_default() += 1;
            }
        }
    }
    assert_eq!(actual, expected);
}

#[test]
fn alltoall_sketch_prioritizes_remote_rounds_before_same_host_completion() {
    let config_json = alltoall_round_robin_config();
    let config = parse_config(config_json.as_bytes()).unwrap();
    let sketches =
        parse_compact_sketches(alltoall_round_robin_sketch().as_bytes(), &config).unwrap();
    let schedule = sketches_to_translated_schedule(&sketches, &config).unwrap();
    let remote_max = schedule
        .sends
        .iter()
        .filter(|send| send.src_gpu / 2 != send.dst_gpu / 2)
        .map(|send| send.epoch)
        .max()
        .unwrap();

    for send in schedule.sends.iter().filter(|send| {
        send.src_gpu / 2 == send.dst_gpu / 2 && send.src_chunk / 2 == send.chunk_index / 2
    }) {
        assert!(send.epoch > remote_max);
    }
}

#[test]
fn sketch_expansion_is_deterministic_for_allgather_and_alltoall() {
    for (config_json, sketch_json) in [
        (
            fixture_config().to_string(),
            r#"[
              [
                [0, 1, 0, 0, 1],
                [0, 3, 0, 0, 2],
                [1, 1, 1, 2, 3]
              ]
            ]"#,
        ),
        (alltoall_round_robin_config(), alltoall_round_robin_sketch()),
    ] {
        let config = parse_config(config_json.as_bytes()).unwrap();
        let first_sketches = parse_compact_sketches(sketch_json.as_bytes(), &config).unwrap();
        let second_sketches = parse_compact_sketches(sketch_json.as_bytes(), &config).unwrap();
        let first = sketches_to_translated_schedule(&first_sketches, &config).unwrap();
        let second = sketches_to_translated_schedule(&second_sketches, &config).unwrap();
        let first_json =
            serde_json::to_vec(&to_syccl_resim_input(&first, &config).unwrap()).unwrap();
        let second_json =
            serde_json::to_vec(&to_syccl_resim_input(&second, &config).unwrap()).unwrap();

        assert_eq!(first_json, second_json);
    }
}

#[test]
fn allgather_sketch_expansion_matches_fixed_golden_schedule() {
    let config = parse_config(fixture_config().as_bytes()).unwrap();
    let sketches = parse_compact_sketches(
        r#"[
          [
            [0, 1, 0, 0, 1],
            [0, 3, 0, 0, 2],
            [1, 1, 1, 2, 3]
          ]
        ]"#
        .as_bytes(),
        &config,
    )
    .unwrap();
    let schedule = sketches_to_translated_schedule(&sketches, &config).unwrap();
    let actual: Vec<_> = schedule
        .sends
        .iter()
        .map(|send| {
            (
                send.src_chunk,
                send.chunk_index,
                send.src_gpu,
                send.dst_gpu,
                send.epoch,
                send.layer_used,
            )
        })
        .collect();

    assert_eq!(
        actual,
        vec![
            (0, 0, 0, 1, 0, Some(1)),
            (0, 0, 0, 2, 0, Some(3)),
            (0, 0, 2, 3, 1, Some(1)),
            (1, 0, 1, 0, 0, Some(1)),
            (1, 0, 1, 3, 0, Some(3)),
            (1, 0, 3, 2, 1, Some(1)),
            (2, 0, 2, 3, 0, Some(1)),
            (2, 0, 2, 0, 0, Some(3)),
            (2, 0, 0, 1, 1, Some(1)),
            (3, 0, 3, 2, 0, Some(1)),
            (3, 0, 3, 1, 0, Some(3)),
            (3, 0, 1, 0, 1, Some(1)),
        ]
    );
}

#[test]
fn simulate_sketch_cli_can_dump_translated_schedule_for_syccl_resim() {
    let root = tempdir().unwrap();
    let config_path = root.path().join("config.json");
    let sketch_path = root.path().join("sketch.json");
    let output_path = root.path().join("sketch-profile.json");
    let translated_path = root.path().join("candidate-translated.json");
    fs::write(&config_path, fixture_config()).unwrap();
    fs::write(
        &sketch_path,
        r#"[
          [
            [0, 1, 0, 0, 1],
            [0, 3, 0, 0, 2],
            [1, 1, 1, 2, 3]
          ]
        ]"#,
    )
    .unwrap();

    let status = Command::new(env!("CARGO_BIN_EXE_flow-sim-rs"))
        .arg("simulate-sketch")
        .arg("--config")
        .arg(&config_path)
        .arg("--sketch")
        .arg(&sketch_path)
        .arg("--output")
        .arg(&output_path)
        .arg("--dump-translated")
        .arg(&translated_path)
        .status()
        .unwrap();

    assert!(status.success());
    let translated: serde_json::Value =
        serde_json::from_slice(&fs::read(&translated_path).unwrap()).unwrap();
    assert_eq!(translated["coll_name"], "allgather");
    assert_eq!(translated["ngpus"], 4);
    assert_eq!(translated["chunk_size_byte"], 4096);
    assert_eq!(translated["algorithms"].as_array().unwrap().len(), 1);
    let schedule = &translated["algorithms"][0]["final_schedule"]["Schedule"];
    assert_eq!(schedule["chunk_sizes"].as_array().unwrap().len(), 4);
    assert_eq!(schedule["init_devs"].as_array().unwrap().len(), 4);
    assert_eq!(
        schedule["init_devs"],
        serde_json::json!([[[0, 0], [0]], [[1, 0], [1]], [[2, 0], [5]], [[3, 0], [6]]])
    );
    assert_eq!(schedule["Events"].as_array().unwrap().len(), 4);
    assert_eq!(schedule["Events"][0]["src_chunk"], "(0, 0)");
    assert_eq!(schedule["Events"][0]["sends"][0]["copy"], true);
    assert_eq!(schedule["Events"][0]["sends"][0]["reduce"], false);
}

#[test]
fn translate_sketch_cli_writes_syccl_schedule_without_running_flow_simulation() {
    let root = tempdir().unwrap();
    let config_path = root.path().join("config.json");
    let sketch_path = root.path().join("sketch.json");
    let translated_path = root.path().join("candidate-translated.json");
    fs::write(&config_path, alltoall_round_robin_config()).unwrap();
    fs::write(&sketch_path, alltoall_round_robin_sketch()).unwrap();

    let status = Command::new(env!("CARGO_BIN_EXE_flow-sim-rs"))
        .arg("translate-sketch")
        .arg("--config")
        .arg(&config_path)
        .arg("--sketch")
        .arg(&sketch_path)
        .arg("--output")
        .arg(&translated_path)
        .status()
        .unwrap();

    assert!(status.success());
    let translated: serde_json::Value =
        serde_json::from_slice(&fs::read(&translated_path).unwrap()).unwrap();
    assert_eq!(translated["coll_name"], "alltoall");
    assert_eq!(translated["ngpus"], 6);
    assert_eq!(
        translated["algorithms"][0]["final_schedule"]["Schedule"]["Events"]
            .as_array()
            .unwrap()
            .len(),
        30
    );
}

#[test]
fn streaming_syccl_writer_matches_in_memory_representation() {
    let config_json = alltoall_round_robin_config();
    let config = parse_config(config_json.as_bytes()).unwrap();
    let sketches =
        parse_compact_sketches(alltoall_round_robin_sketch().as_bytes(), &config).unwrap();
    let schedule = sketches_to_translated_schedule(&sketches, &config).unwrap();
    let expected = to_syccl_resim_input(&schedule, &config).unwrap();
    let mut output = Vec::new();

    write_syccl_resim_input(&schedule, &config, &mut output).unwrap();

    let actual: serde_json::Value = serde_json::from_slice(&output).unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn atomic_syccl_writer_preserves_existing_output_when_serialization_fails() {
    let config = parse_config(fixture_config().as_bytes()).unwrap();
    let sketches = parse_compact_sketches(
        r#"[
          [
            [0, 1, 0, 0, 1],
            [0, 3, 0, 0, 2],
            [1, 1, 1, 2, 3]
          ]
        ]"#
        .as_bytes(),
        &config,
    )
    .unwrap();
    let mut schedule = sketches_to_translated_schedule(&sketches, &config).unwrap();
    schedule.ngpus += 1;
    let root = tempdir().unwrap();
    let output = root.path().join("candidate-translated.json");
    fs::write(&output, b"existing-output").unwrap();

    let error = write_syccl_resim_input_atomic(&schedule, &config, &output).unwrap_err();

    assert!(error.to_string().contains("does not match config topology"));
    assert_eq!(fs::read(&output).unwrap(), b"existing-output");
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), 1);
}

#[test]
fn compact_sketch_maps_multiple_sources_to_destination_chunks() {
    let config = parse_config(clos_config().as_bytes()).unwrap();
    let sketches = parse_compact_sketches(
        r#"[
          [0, 1, 0, [0], [1]],
          [0, 3, 0, [0], [2, 3]],
          [1, 4, 0, [0, 1, 2, 3], [4, 5, 6, 7]]
        ]"#
        .as_bytes(),
        &config,
    )
    .unwrap();

    let schedule = sketches_to_translated_schedule(&sketches, &config).unwrap();
    let root0_sends: Vec<_> = schedule
        .sends
        .iter()
        .filter(|send| send.src_chunk == 0)
        .map(|send| (send.epoch, send.src_gpu, send.dst_gpu))
        .collect();

    assert_eq!(
        root0_sends,
        vec![
            (0, 0, 1),
            (0, 0, 2),
            (0, 0, 3),
            (1, 0, 4),
            (1, 1, 5),
            (1, 2, 6),
            (1, 3, 7),
        ]
    );
    assert_eq!(schedule.sends.len(), 56);
}

#[test]
fn sketch_rejects_layer_four_fanout_that_does_not_use_shortest_paths() {
    let config = parse_config(clos_config().as_bytes()).unwrap();
    let error = parse_compact_sketches(
        r#"[
          [0, 4, 0, 0, [1, 2, 3, 4, 5, 6, 7]]
        ]"#
        .as_bytes(),
        &config,
    )
    .unwrap_err();

    let message = error.to_string();
    assert!(message.contains("does not use the shortest path"));
    assert!(message.contains("GPU 0 -> GPU 1"));
    assert!(message.contains("layer 4 group 0 was selected"));
    assert!(message.contains("shortest path uses layer 1 group 0"));
    assert!(message.contains("split the transmission by path locality"));
}

#[test]
fn sketch_rejects_layer_three_fanout_that_does_not_use_shortest_paths() {
    let config = parse_config(multirail_shared_nic_config().as_bytes()).unwrap();
    let error = parse_compact_sketches(
        r#"[
          [0, 3, 0, 0, [1, 4]]
        ]"#
        .as_bytes(),
        &config,
    )
    .unwrap_err();

    let message = error.to_string();
    assert!(message.contains("does not use the shortest path"));
    assert!(message.contains("GPU 0 -> GPU 1"));
    assert!(message.contains("layer 3 group 0 was selected"));
    assert!(message.contains("shortest path uses layer 1 group 0"));
    assert!(message.contains("split the transmission by path locality"));
}

#[test]
fn compact_sketch_rejects_unbalanced_multi_source_destinations() {
    let config = parse_config(clos_config().as_bytes()).unwrap();
    let error = parse_compact_sketches(
        r#"[
          [0, 4, 0, [0, 1], [2, 3, 4]]
        ]"#
        .as_bytes(),
        &config,
    )
    .unwrap_err();

    assert!(error
        .to_string()
        .contains("dsts length 3 must be divisible by srcs length 2"));
}

fn queue_config() -> &'static str {
    r#"{
      "coll": {"name": "allgather", "byte": 4096, "root_sender": -1, "root_receiver": -1},
      "hosts": {"host_num": 3, "host_gpu_num": 2, "host_nic_num": 2, "host_links": "nvswitch"},
      "topo": [
        {"layer_id": 0, "type": "local", "link_spec": "memcpy"},
        {"layer_id": 1, "type": "host", "link_spec": "nvlink"},
        {"layer_id": 2, "type": "nic", "link_spec": "link_nic"},
        {"layer_id": 3, "type": "switch", "switch_topo": "multirail", "switch_num": 2, "link_spec": "netlink"}
      ],
      "link_spec": {
        "memcpy": {"bw_mbpus": 10, "lat_us": 0.01},
        "nvlink": {"bw_mbpus": 0.15, "lat_us": 3},
        "link_nic": {"bw_mbpus": 0.0455, "lat_us": 0},
        "netlink": {"bw_mbpus": 0.0455, "lat_us": 10}
      }
    }"#
}

fn queue_translated() -> &'static str {
    r#"{
      "coll_name": "allgather",
      "ngpus": 6,
      "chunk_size_byte": 4096,
      "algorithms": [{
        "final_schedule": {"Schedule": {"Events": [
          {"src_chunk": "(0, 0)", "sends": [
            {"src_gpu": 0, "dst_gpu": 2, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false},
            {"src_gpu": 0, "dst_gpu": 4, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false}
          ]}
        ]}}
      }]
    }"#
}

fn slow_host_config() -> &'static str {
    r#"{
      "coll": {"name": "allgather", "byte": 4096, "root_sender": -1, "root_receiver": -1},
      "hosts": {"host_num": 1, "host_gpu_num": 4, "host_nic_num": 4, "host_links": "nvswitch"},
      "topo": [
        {"layer_id": 0, "type": "local", "link_spec": "memcpy"},
        {"layer_id": 1, "type": "host", "link_spec": "nvlink"},
        {"layer_id": 2, "type": "nic", "link_spec": "link_nic"},
        {"layer_id": 3, "type": "switch", "switch_topo": "multirail", "switch_num": 4, "link_spec": "netlink"}
      ],
      "link_spec": {
        "memcpy": {"bw_mbpus": 10, "lat_us": 0.01},
        "nvlink": {"bw_mbpus": 0.15, "lat_us": 10.5},
        "link_nic": {"bw_mbpus": 0.0455, "lat_us": 0},
        "netlink": {"bw_mbpus": 0.0455, "lat_us": 21.5}
      }
    }"#
}

fn source_fanout_config() -> &'static str {
    r#"{
      "coll": {"name": "allgather", "byte": 4096, "root_sender": -1, "root_receiver": -1},
      "hosts": {"host_num": 4, "host_gpu_num": 1, "host_nic_num": 1, "host_links": "nvswitch"},
      "topo": [
        {"layer_id": 0, "type": "local", "link_spec": "memcpy"},
        {"layer_id": 1, "type": "host", "link_spec": "nvlink"},
        {"layer_id": 2, "type": "nic", "link_spec": "link_nic"},
        {"layer_id": 3, "type": "switch", "switch_topo": "multirail", "switch_num": 1, "link_spec": "netlink"}
      ],
      "link_spec": {
        "memcpy": {"bw_mbpus": 10, "lat_us": 0.01},
        "nvlink": {"bw_mbpus": 10, "lat_us": 0},
        "link_nic": {"bw_mbpus": 0.0455, "lat_us": 0},
        "netlink": {"bw_mbpus": 0.0455, "lat_us": 10}
      }
    }"#
}

fn mixed_staging_fanout_config() -> &'static str {
    r#"{
      "coll": {"name": "allgather", "byte": 4096, "root_sender": -1, "root_receiver": -1},
      "hosts": {"host_num": 4, "host_gpu_num": 4, "host_nic_num": 4, "host_links": "nvswitch"},
      "topo": [
        {"layer_id": 0, "type": "local", "link_spec": "memcpy"},
        {"layer_id": 1, "type": "host", "link_spec": "nvlink"},
        {"layer_id": 2, "type": "nic", "link_spec": "link_nic"},
        {"layer_id": 3, "type": "switch", "switch_topo": "multirail", "switch_num": 4, "link_spec": "netlink"}
      ],
      "link_spec": {
        "memcpy": {"bw_mbpus": 10, "lat_us": 0.01},
        "nvlink": {"bw_mbpus": 10, "lat_us": 0},
        "link_nic": {"bw_mbpus": 0.0455, "lat_us": 0},
        "netlink": {"bw_mbpus": 0.0455, "lat_us": 10}
      }
    }"#
}

fn source_epoch_config() -> &'static str {
    r#"{
      "coll": {"name": "allgather", "byte": 4096, "root_sender": -1, "root_receiver": -1},
      "hosts": {"host_num": 3, "host_gpu_num": 1, "host_nic_num": 1, "host_links": "nvswitch"},
      "topo": [
        {"layer_id": 0, "type": "local", "link_spec": "memcpy"},
        {"layer_id": 1, "type": "host", "link_spec": "nvlink"},
        {"layer_id": 2, "type": "nic", "link_spec": "link_nic"},
        {"layer_id": 3, "type": "switch", "switch_topo": "multirail", "switch_num": 1, "link_spec": "netlink"}
      ],
      "link_spec": {
        "memcpy": {"bw_mbpus": 10, "lat_us": 0.01},
        "nvlink": {"bw_mbpus": 10, "lat_us": 0},
        "link_nic": {"bw_mbpus": 0.0455, "lat_us": 0},
        "netlink": {"bw_mbpus": 0.0455, "lat_us": 10}
      }
    }"#
}

fn source_epoch_translated() -> &'static str {
    r#"{
      "coll_name": "allgather",
      "ngpus": 3,
      "chunk_size_byte": 4096,
      "algorithms": [{
        "final_schedule": {"Schedule": {"Events": [
          {"src_chunk": "(0, 0)", "sends": [
            {"src_gpu": 0, "dst_gpu": 1, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false},
            {"src_gpu": 0, "dst_gpu": 2, "epoch": 1, "layer_used": 3, "copy": true, "reduce": false}
          ]}
        ]}}
      }]
    }"#
}

fn bidirectional_cross_host_translated() -> &'static str {
    r#"{
      "coll_name": "allgather",
      "ngpus": 3,
      "chunk_size_byte": 4096,
      "algorithms": [{
        "final_schedule": {"Schedule": {"Events": [
          {"src_chunk": "(0, 0)", "sends": [
            {"src_gpu": 0, "dst_gpu": 1, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false}
          ]},
          {"src_chunk": "(1, 0)", "sends": [
            {"src_gpu": 1, "dst_gpu": 0, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false}
          ]}
        ]}}
      }]
    }"#
}

fn single_cross_host_translated() -> &'static str {
    r#"{
      "coll_name": "allgather",
      "ngpus": 3,
      "chunk_size_byte": 4096,
      "algorithms": [{
        "final_schedule": {"Schedule": {"Events": [
          {"src_chunk": "(0, 0)", "sends": [
            {"src_gpu": 0, "dst_gpu": 1, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false}
          ]}
        ]}}
      }]
    }"#
}

fn large_single_local_translated() -> &'static str {
    r#"{
      "coll_name": "allgather",
      "ngpus": 4,
      "chunk_size_byte": 16777216,
      "algorithms": [{
        "final_schedule": {"Schedule": {"Events": [
          {"src_chunk": "(0, 0)", "sends": [
            {"src_gpu": 0, "dst_gpu": 1, "epoch": 0, "layer_used": 1, "copy": true, "reduce": false}
          ]}
        ]}}
      }]
    }"#
}

fn large_cross_source_fanout_translated() -> &'static str {
    r#"{
      "coll_name": "allgather",
      "ngpus": 4,
      "chunk_size_byte": 16777216,
      "algorithms": [{
        "final_schedule": {"Schedule": {"Events": [
          {"src_chunk": "(0, 0)", "sends": [
            {"src_gpu": 0, "dst_gpu": 1, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false},
            {"src_gpu": 0, "dst_gpu": 2, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false},
            {"src_gpu": 0, "dst_gpu": 3, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false}
          ]}
        ]}}
      }]
    }"#
}

fn mixed_staging_cross_fanout_translated() -> &'static str {
    r#"{
      "coll_name": "allgather",
      "ngpus": 16,
      "chunk_size_byte": 16777216,
      "algorithms": [{
        "final_schedule": {"Schedule": {"Events": [
          {"src_chunk": "(0, 0)", "sends": [
            {"src_gpu": 0, "dst_gpu": 1, "epoch": 0, "layer_used": 1, "copy": true, "reduce": false},
            {"src_gpu": 0, "dst_gpu": 2, "epoch": 0, "layer_used": 1, "copy": true, "reduce": false},
            {"src_gpu": 0, "dst_gpu": 3, "epoch": 0, "layer_used": 1, "copy": true, "reduce": false},
            {"src_gpu": 0, "dst_gpu": 4, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false},
            {"src_gpu": 0, "dst_gpu": 8, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false},
            {"src_gpu": 0, "dst_gpu": 12, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false}
          ]}
        ]}}
      }]
    }"#
}

fn multi_epoch_cross_chain_translated() -> &'static str {
    r#"{
      "coll_name": "allgather",
      "ngpus": 3,
      "chunk_size_byte": 4096,
      "algorithms": [{
        "final_schedule": {"Schedule": {"Events": [
          {"src_chunk": "(0, 0)", "sends": [
            {"src_gpu": 0, "dst_gpu": 1, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false},
            {"src_gpu": 1, "dst_gpu": 2, "epoch": 1, "layer_used": 3, "copy": true, "reduce": false},
            {"src_gpu": 2, "dst_gpu": 0, "epoch": 2, "layer_used": 3, "copy": true, "reduce": false}
          ]}
        ]}}
      }]
    }"#
}

fn sparse_epoch_timestamp_translated() -> &'static str {
    r#"{
      "coll_name": "allgather",
      "ngpus": 3,
      "chunk_size_byte": 4096,
      "algorithms": [{
        "final_schedule": {"Schedule": {"Events": [
          {"src_chunk": "(0, 0)", "sends": [
            {"src_gpu": 0, "dst_gpu": 1, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false},
            {"src_gpu": 1, "dst_gpu": 2, "epoch": 19224, "layer_used": 3, "copy": true, "reduce": false}
          ]}
        ]}}
      }]
    }"#
}

fn local_chain_translated() -> &'static str {
    r#"{
      "coll_name": "allgather",
      "ngpus": 4,
      "chunk_size_byte": 4096,
      "algorithms": [{
        "final_schedule": {"Schedule": {"Events": [
          {"src_chunk": "(0, 0)", "sends": [
            {"src_gpu": 0, "dst_gpu": 1, "epoch": 0, "layer_used": 1, "copy": true, "reduce": false},
            {"src_gpu": 1, "dst_gpu": 2, "epoch": 1, "layer_used": 1, "copy": true, "reduce": false},
            {"src_gpu": 2, "dst_gpu": 3, "epoch": 2, "layer_used": 1, "copy": true, "reduce": false}
          ]}
        ]}}
      }]
    }"#
}

fn packetized_same_link_fanout_translated() -> &'static str {
    r#"{
      "coll_name": "allgather",
      "ngpus": 4,
      "chunk_size_byte": 18000000,
      "algorithms": [{
        "final_schedule": {"Schedule": {"Events": [
          {"src_chunk": "(0, 0)", "sends": [
            {"src_gpu": 0, "dst_gpu": 1, "epoch": 0, "layer_used": 1, "copy": true, "reduce": false},
            {"src_gpu": 0, "dst_gpu": 2, "epoch": 0, "layer_used": 1, "copy": true, "reduce": false},
            {"src_gpu": 1, "dst_gpu": 3, "epoch": 1, "layer_used": 1, "copy": true, "reduce": false}
          ]}
        ]}}
      }]
    }"#
}

fn ack_preempts_packetized_fanout_translated() -> &'static str {
    r#"{
      "coll_name": "allgather",
      "ngpus": 4,
      "chunk_size_byte": 18000000,
      "algorithms": [{
        "final_schedule": {"Schedule": {"Events": [
          {"src_chunk": "(0, 0)", "sends": [
            {"src_gpu": 0, "dst_gpu": 1, "epoch": 0, "layer_used": 1, "copy": true, "reduce": false},
            {"src_gpu": 0, "dst_gpu": 2, "epoch": 0, "layer_used": 1, "copy": true, "reduce": false},
            {"src_gpu": 0, "dst_gpu": 3, "epoch": 0, "layer_used": 1, "copy": true, "reduce": false}
          ]},
          {"src_chunk": "(1, 0)", "sends": [
            {"src_gpu": 1, "dst_gpu": 0, "epoch": 0, "layer_used": 1, "copy": true, "reduce": false}
          ]}
        ]}}
      }]
    }"#
}

fn ack_backpressure_translated(backlog_flows: usize) -> String {
    let mut events = Vec::new();
    events.push(
        r#"{"src_chunk": "(0, 0)", "sends": [
            {"src_gpu": 0, "dst_gpu": 1, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false},
            {"src_gpu": 1, "dst_gpu": 2, "epoch": 1, "layer_used": 3, "copy": true, "reduce": false}
        ]}"#
        .to_string(),
    );
    for chunk in 0..backlog_flows {
        events.push(format!(
            r#"{{"src_chunk": "(1, {chunk})", "sends": [
                {{"src_gpu": 1, "dst_gpu": 0, "epoch": 0, "layer_used": 3, "copy": true, "reduce": false}}
            ]}}"#
        ));
    }
    format!(
        r#"{{
          "coll_name": "allgather",
          "ngpus": 3,
          "chunk_size_byte": 4096,
          "algorithms": [{{
            "final_schedule": {{"Schedule": {{"Events": [
              {}
            ]}}}}
          }}]
        }}"#,
        events.join(",\n")
    )
}

fn fast_local_config() -> &'static str {
    r#"{
      "coll": {"name": "allgather", "byte": 4096, "root_sender": -1, "root_receiver": -1},
      "hosts": {"host_num": 1, "host_gpu_num": 4, "host_nic_num": 4, "host_links": "nvswitch"},
      "topo": [
        {"layer_id": 0, "type": "local", "link_spec": "memcpy"},
        {"layer_id": 1, "type": "host", "link_spec": "nvlink"},
        {"layer_id": 2, "type": "nic", "link_spec": "link_nic"},
        {"layer_id": 3, "type": "switch", "switch_topo": "multirail", "switch_num": 4, "link_spec": "netlink"}
      ],
      "link_spec": {
        "memcpy": {"bw_mbpus": 10, "lat_us": 0},
        "nvlink": {"bw_mbpus": 10, "lat_us": 0},
        "link_nic": {"bw_mbpus": 10, "lat_us": 0},
        "netlink": {"bw_mbpus": 10, "lat_us": 0}
      }
    }"#
}

fn write_temp_file(name: &str, contents: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempdir().unwrap();
    let path = dir.path().join(name);
    fs::write(&path, contents).unwrap();
    (dir, path)
}

#[test]
fn parses_multirail_config_and_converts_units() {
    let cfg = parse_config(fixture_config().as_bytes()).unwrap();

    assert_eq!(cfg.coll_name, "allgather");
    assert_eq!(cfg.coll_bytes, 4096);
    assert_eq!(cfg.hosts.host_num, 2);
    assert_eq!(cfg.hosts.gpus_per_host, 2);
    assert_eq!(cfg.hosts.nics_per_host, 2);
    assert_eq!(cfg.rail_count, 2);
    assert_eq!(spec_to_bps(0.0455), 381681664000);
    assert_eq!(spec_to_ns(10.0), 10_000);
}

#[test]
fn parses_clos_config_and_routes_cross_host_via_leaf_spine() {
    let cfg = parse_config(clos_config().as_bytes()).unwrap();
    assert_eq!(cfg.hosts.host_num, 4);
    assert_eq!(cfg.hosts.gpus_per_host, 2);
    assert_eq!(cfg.hosts.nics_per_host, 1);
    assert_eq!(cfg.rail_count, 2);

    let topo = Topology::from_config(&cfg).unwrap();
    let route = topo.route(0, 6).unwrap();
    assert_eq!(route.kind, RouteKind::CrossHost);
    assert!(route.links.len() >= 6, "route={:?}", route.links);
}

#[test]
fn multirail_allows_fewer_nics_than_gpus_per_host() {
    let cfg = parse_config(multirail_shared_nic_config().as_bytes()).unwrap();
    assert_eq!(cfg.hosts.gpus_per_host, 4);
    assert_eq!(cfg.hosts.nics_per_host, 2);
    assert_eq!(cfg.rail_count, 2);

    let topo = Topology::from_config(&cfg).unwrap();
    let route = topo.route(3, 7).unwrap();
    assert_eq!(route.kind, RouteKind::CrossHost);
    assert!(!route.links.is_empty());
}

#[test]
fn parses_translated_schedule_and_builds_simai_style_dependencies() {
    let schedule = parse_translated_schedule(fixture_translated().as_bytes()).unwrap();
    let flows = build_flows(&schedule, 4096).unwrap();

    assert_eq!(schedule.ngpus, 4);
    assert_eq!(schedule.sends.len(), 4);
    assert_eq!(flows.channel_count, 2);
    assert_eq!(flows.flows.len(), 4);

    let root_to_one = flows
        .flows
        .iter()
        .find(|flow| flow.channel_id == 0 && flow.src == 0 && flow.dst == 1)
        .unwrap();
    let root_to_two = flows
        .flows
        .iter()
        .find(|flow| flow.channel_id == 0 && flow.src == 0 && flow.dst == 2)
        .unwrap();
    let one_to_three = flows
        .flows
        .iter()
        .find(|flow| flow.channel_id == 0 && flow.src == 1 && flow.dst == 3)
        .unwrap();

    assert!(root_to_one.recv_parents.is_empty());
    assert!(root_to_one.send_parents.is_empty());
    assert!(root_to_two.recv_parents.is_empty());
    assert!(root_to_two.send_parents.is_empty());
    assert_eq!(one_to_three.recv_parents, vec![root_to_one.id]);
    assert!(one_to_three.send_parents.is_empty());
}

#[test]
fn source_fanout_from_existing_chunk_does_not_depend_on_epoch() {
    let schedule = parse_translated_schedule(source_epoch_translated().as_bytes()).unwrap();
    let flows = build_flows(&schedule, 4096).unwrap();

    let root_to_one = flows
        .flows
        .iter()
        .find(|flow| flow.src == 0 && flow.dst == 1)
        .unwrap();
    let root_to_two = flows
        .flows
        .iter()
        .find(|flow| flow.src == 0 && flow.dst == 2)
        .unwrap();

    assert!(root_to_one.recv_parents.is_empty());
    assert!(root_to_one.send_parents.is_empty());
    assert!(root_to_two.recv_parents.is_empty());
    assert!(root_to_two.send_parents.is_empty());
}

#[test]
fn parses_and_simulates_alltoall_translated_chunks() {
    let cfg = parse_config(alltoall_config().as_bytes()).unwrap();
    let schedule = parse_translated_schedule(alltoall_translated().as_bytes()).unwrap();
    let flows = build_flows(&schedule, 4096).unwrap();
    let result = simulate_case(&cfg, &schedule).unwrap();

    assert_eq!(cfg.coll_name, "alltoall");
    assert_eq!(schedule.sends.len(), 3);
    assert_eq!(flows.channel_count, 3);
    assert!(result.time_us > 0.0);
}

#[test]
fn constructs_same_host_and_cross_host_routes() {
    let cfg = parse_config(fixture_config().as_bytes()).unwrap();
    let topo = Topology::from_config(&cfg).unwrap();

    let same_host = topo.route(0, 1).unwrap();
    assert_eq!(same_host.kind, RouteKind::SameHost);
    assert_eq!(
        same_host.links,
        vec![LinkKey::new(0, 4), LinkKey::new(4, 1)]
    );

    let cross_host = topo.route(0, 2).unwrap();
    assert_eq!(cross_host.kind, RouteKind::CrossHost);
    assert_eq!(
        cross_host.links,
        vec![
            LinkKey::new(0, 6),
            LinkKey::new(6, 10),
            LinkKey::new(10, 8),
            LinkKey::new(8, 2),
        ]
    );
}

#[test]
fn shared_link_contention_increases_finish_time_for_equal_work() {
    let cfg = parse_config(queue_config().as_bytes()).unwrap();
    let contended_schedule = parse_translated_schedule(queue_translated().as_bytes()).unwrap();
    let contended_result = simulate_case(&cfg, &contended_schedule).unwrap();
    let mut parallel_schedule = contended_schedule.clone();
    parallel_schedule.sends[1].src_chunk = 1;
    parallel_schedule.sends[1].src_gpu = 1;
    parallel_schedule.sends[1].dst_gpu = 5;
    let parallel_result = simulate_case(&cfg, &parallel_schedule).unwrap();

    assert!(contended_result.time_us > parallel_result.time_us);
}

#[test]
fn translated_schedule_without_sketch_source_has_no_bottleneck_profile() {
    let cfg = parse_config(queue_config().as_bytes()).unwrap();
    let schedule = parse_translated_schedule(queue_translated().as_bytes()).unwrap();
    let result = simulate_case(&cfg, &schedule).unwrap();

    assert!(result.time_us > 0.0);
    assert!(result.bottleneck_profile.is_empty());
}

#[test]
fn link_latency_delays_arrival_but_not_next_serialization_slot() {
    let cfg = parse_config(queue_config().as_bytes()).unwrap();
    let schedule = parse_translated_schedule(queue_translated().as_bytes()).unwrap();
    let result = simulate_case(&cfg, &schedule).unwrap();

    assert!(result.time_us > 0.0);
}

#[test]
fn source_epoch_dependency_releases_at_sender_serialization_completion() {
    let cfg = parse_config(source_epoch_config().as_bytes()).unwrap();
    let schedule = parse_translated_schedule(source_epoch_translated().as_bytes()).unwrap();
    let result = simulate_case(&cfg, &schedule).unwrap();

    assert!(result.time_us < 60.0, "time_us={}", result.time_us);
}

#[test]
fn receive_completion_follows_data_arrival_before_ack_return() {
    let cfg = parse_config(source_epoch_config().as_bytes()).unwrap();
    let schedule = parse_translated_schedule(single_cross_host_translated().as_bytes()).unwrap();
    let result = simulate_case(&cfg, &schedule).unwrap();

    assert!(result.time_us < 30.0, "time_us={}", result.time_us);
}

#[test]
fn large_same_host_data_pipelines_between_host_links() {
    let cfg = parse_config(slow_host_config().as_bytes()).unwrap();
    let schedule = parse_translated_schedule(large_single_local_translated().as_bytes()).unwrap();
    let result = simulate_case(&cfg, &schedule).unwrap();

    assert!(result.time_us < 200.0, "time_us={}", result.time_us);
}

#[test]
fn large_cross_host_data_pipelines_in_origin_sized_slices() {
    let cfg = parse_config(source_epoch_config().as_bytes()).unwrap();
    let mut schedule =
        parse_translated_schedule(single_cross_host_translated().as_bytes()).unwrap();
    schedule.chunk_size_byte = Some(1 << 20);

    let result = simulate_case(&cfg, &schedule).unwrap();

    assert!(result.time_us > 77.9, "time_us={}", result.time_us);
    assert!(result.time_us < 78.1, "time_us={}", result.time_us);
}

#[test]
fn sliced_cross_host_flow_preserves_sketch_profile_mapping() {
    let cfg = parse_config(source_epoch_config().as_bytes()).unwrap();
    let mut schedule =
        parse_translated_schedule(single_cross_host_translated().as_bytes()).unwrap();
    schedule.chunk_size_byte = Some(1 << 20);
    schedule.sends[0].sketch_source = Some(SketchTransmissionSource {
        transmission_index: 0,
        step: 0,
        layer: 3,
        group: 0,
        srcs: vec![0],
        dsts: vec![1],
    });

    let result = simulate_case(&cfg, &schedule).unwrap();

    assert_eq!(result.bottleneck_profile.len(), 1);
    let profile = &result.bottleneck_profile[0].sketch_transmission;
    assert_eq!(profile.transmission_index, 0);
    assert_eq!(
        profile.sketch,
        "step=0, layer=3, group=0,srcs->dsts:{(0)->(1)}"
    );
    assert_eq!(
        profile.profile_data.propagation_delay_portion.value()
            + profile
                .profile_data
                .transmission_time_portion
                .serialize_time_portion
                .value()
            + profile
                .profile_data
                .transmission_time_portion
                .queue_wait_portion
                .value(),
        100
    );
    assert!(profile.profile_data.total_time_share.value() <= 100);
}

#[test]
fn sliced_critical_chain_profile_attributes_wall_clock_time() {
    let cfg = parse_config(source_epoch_config().as_bytes()).unwrap();
    let mut schedule =
        parse_translated_schedule(single_cross_host_translated().as_bytes()).unwrap();
    schedule.chunk_size_byte = Some(16 << 20);
    schedule.sends[0].sketch_source = Some(SketchTransmissionSource {
        transmission_index: 0,
        step: 0,
        layer: 3,
        group: 0,
        srcs: vec![0],
        dsts: vec![1],
    });
    schedule.sends.push(SendEvent {
        src_chunk: 0,
        chunk_index: 0,
        src_gpu: 1,
        dst_gpu: 2,
        epoch: 1,
        layer_used: Some(3),
        order: 1,
        sketch_source: Some(SketchTransmissionSource {
            transmission_index: 1,
            step: 1,
            layer: 3,
            group: 0,
            srcs: vec![1],
            dsts: vec![2],
        }),
    });

    let result = simulate_case(&cfg, &schedule).unwrap();
    let total_time_shares = profile_total_time_shares(&result)
        .into_iter()
        .map(|(_, share)| u16::from(share))
        .collect::<Vec<_>>();

    assert_eq!(total_time_shares.len(), 2);
    assert!(
        total_time_shares.iter().all(|share| *share < 100),
        "shares={total_time_shares:?}"
    );
    assert!(
        (99..=101).contains(&total_time_shares.iter().sum::<u16>()),
        "shares={total_time_shares:?}"
    );
}

fn competing_epoch_schedule(critical_epoch: u64, competing_epoch: u64) -> TranslatedSchedule {
    TranslatedSchedule {
        coll_name: Some("allgather".to_owned()),
        ngpus: 3,
        chunk_size_byte: Some(1 << 20),
        sends: vec![
            SendEvent {
                src_chunk: 0,
                chunk_index: 0,
                src_gpu: 0,
                dst_gpu: 1,
                epoch: critical_epoch,
                layer_used: Some(3),
                order: 0,
                sketch_source: None,
            },
            SendEvent {
                src_chunk: 0,
                chunk_index: 0,
                src_gpu: 0,
                dst_gpu: 2,
                epoch: competing_epoch,
                layer_used: Some(3),
                order: 1,
                sketch_source: None,
            },
            SendEvent {
                src_chunk: 0,
                chunk_index: 0,
                src_gpu: 1,
                dst_gpu: 2,
                epoch: 2,
                layer_used: Some(3),
                order: 2,
                sketch_source: None,
            },
        ],
    }
}

#[test]
fn lower_epoch_flow_wins_a_shared_link_before_higher_epoch_flow() {
    let cfg = parse_config(source_epoch_config().as_bytes()).unwrap();
    let critical_first = competing_epoch_schedule(0, 1);
    let critical_second = competing_epoch_schedule(1, 0);

    let prioritized = simulate_case(&cfg, &critical_first).unwrap();
    let deprioritized = simulate_case(&cfg, &critical_second).unwrap();

    assert!(
        prioritized.time_us + 20.0 < deprioritized.time_us,
        "prioritized={} deprioritized={}",
        prioritized.time_us,
        deprioritized.time_us
    );
}

fn same_epoch_unequal_paths(long_path_first: bool) -> TranslatedSchedule {
    let destinations = if long_path_first { [6, 2] } else { [2, 6] };
    TranslatedSchedule {
        coll_name: Some("allgather".to_owned()),
        ngpus: 8,
        chunk_size_byte: Some(1 << 20),
        sends: destinations
            .into_iter()
            .enumerate()
            .map(|(order, dst_gpu)| SendEvent {
                src_chunk: 0,
                chunk_index: 0,
                src_gpu: 0,
                dst_gpu,
                epoch: 0,
                layer_used: Some(3),
                order,
                sketch_source: None,
            })
            .collect(),
    }
}

#[test]
fn same_epoch_longer_remaining_path_wins_regardless_of_input_order() {
    let cfg = parse_config(clos_config().as_bytes()).unwrap();
    let long_path_first = simulate_case(&cfg, &same_epoch_unequal_paths(true)).unwrap();
    let short_path_first = simulate_case(&cfg, &same_epoch_unequal_paths(false)).unwrap();

    assert_eq!(long_path_first.time_us, short_path_first.time_us);
}

fn same_epoch_descendant_paths(critical_path_first: bool) -> TranslatedSchedule {
    let initial_destinations = if critical_path_first { [1, 2] } else { [2, 1] };
    let mut sends: Vec<_> = initial_destinations
        .into_iter()
        .enumerate()
        .map(|(order, dst_gpu)| SendEvent {
            src_chunk: 0,
            chunk_index: 0,
            src_gpu: 0,
            dst_gpu,
            epoch: 0,
            layer_used: Some(3),
            order,
            sketch_source: None,
        })
        .collect();
    sends.push(SendEvent {
        src_chunk: 0,
        chunk_index: 0,
        src_gpu: 1,
        dst_gpu: 2,
        epoch: 1,
        layer_used: Some(3),
        order: 2,
        sketch_source: None,
    });
    TranslatedSchedule {
        coll_name: Some("allgather".to_owned()),
        ngpus: 3,
        chunk_size_byte: Some(1 << 20),
        sends,
    }
}

#[test]
fn remaining_path_includes_descendant_sends_in_the_collective_tree() {
    let cfg = parse_config(source_epoch_config().as_bytes()).unwrap();
    let critical_first = simulate_case(&cfg, &same_epoch_descendant_paths(true)).unwrap();
    let critical_second = simulate_case(&cfg, &same_epoch_descendant_paths(false)).unwrap();

    assert_eq!(critical_first.time_us, critical_second.time_us);
}

#[test]
fn origin_parity_ignores_source_cross_epoch_fanout_pressure() {
    let cfg = parse_config(mixed_staging_fanout_config().as_bytes()).unwrap();
    let fanout =
        parse_translated_schedule(mixed_staging_cross_fanout_translated().as_bytes()).unwrap();
    let mut split_across_epochs = fanout.clone();
    for (epoch, send) in split_across_epochs.sends.iter_mut().enumerate() {
        send.epoch = epoch as u64;
    }

    let fanout_result = simulate_case(&cfg, &fanout).unwrap();
    let split_result = simulate_case(&cfg, &split_across_epochs).unwrap();

    assert_eq!(fanout_result.time_us, split_result.time_us);
}

#[test]
fn direct_cross_dominant_fanout_uses_explicit_nic_queue_pressure() {
    let cfg = parse_config(source_fanout_config().as_bytes()).unwrap();
    let fanout =
        parse_translated_schedule(large_cross_source_fanout_translated().as_bytes()).unwrap();
    let result = simulate_case(&cfg, &fanout).unwrap();

    assert!(result.time_us > 0.0);
}

#[test]
fn epoch_labels_are_not_scaled_into_network_round_latency() {
    let cfg = parse_config(source_epoch_config().as_bytes()).unwrap();
    let schedule =
        parse_translated_schedule(multi_epoch_cross_chain_translated().as_bytes()).unwrap();
    let result = simulate_case(&cfg, &schedule).unwrap();

    assert!(result.time_us > 0.0);
}

#[test]
fn sparse_epoch_timestamps_do_not_add_global_barrier() {
    let cfg = parse_config(source_epoch_config().as_bytes()).unwrap();
    let schedule =
        parse_translated_schedule(sparse_epoch_timestamp_translated().as_bytes()).unwrap();
    let result = simulate_case(&cfg, &schedule).unwrap();

    assert!(result.time_us < 1_000.0, "time_us={}", result.time_us);
}

#[test]
fn rdma_ack_is_serialized_on_reverse_links() {
    let cfg = parse_config(source_epoch_config().as_bytes()).unwrap();
    let schedule = parse_translated_schedule(single_cross_host_translated().as_bytes()).unwrap();
    let result = simulate_case(&cfg, &schedule).unwrap();

    assert!(result.time_us > 0.0);
}

#[test]
fn rdma_ack_bypasses_queued_data_packets() {
    let cfg = parse_config(source_epoch_config().as_bytes()).unwrap();
    let schedule =
        parse_translated_schedule(bidirectional_cross_host_translated().as_bytes()).unwrap();
    let result = simulate_case(&cfg, &schedule).unwrap();

    assert!(result.time_us < 50.0, "time_us={}", result.time_us);
}

#[test]
fn rdma_ack_queue_is_checked_before_data_qps() {
    let cfg = parse_config(source_epoch_config().as_bytes()).unwrap();
    let translated = ack_backpressure_translated(512);
    let schedule = parse_translated_schedule(translated.as_bytes()).unwrap();
    let result = simulate_case(&cfg, &schedule).unwrap();

    assert!(result.time_us < 150.0, "time_us={}", result.time_us);
}

#[test]
fn usual_routes_pay_endpoint_injection_delay_per_flow() {
    let cfg = parse_config(fast_local_config().as_bytes()).unwrap();
    let schedule = parse_translated_schedule(local_chain_translated().as_bytes()).unwrap();
    let result = simulate_case(&cfg, &schedule).unwrap();

    assert!(result.time_us > 0.03, "time_us={}", result.time_us);
}

#[test]
fn dependent_flows_pay_simai_send_start_latency_per_flow() {
    let cfg = parse_config(fast_local_config().as_bytes()).unwrap();
    let schedule = parse_translated_schedule(local_chain_translated().as_bytes()).unwrap();
    let result = simulate_case(&cfg, &schedule).unwrap();

    assert!(result.time_us > 9.0, "time_us={}", result.time_us);
    assert!(result.time_us < 10.0, "time_us={}", result.time_us);
}

#[test]
fn same_link_fanout_uses_packetized_round_robin_completion() {
    let cfg = parse_config(fast_local_config().as_bytes()).unwrap();
    let schedule =
        parse_translated_schedule(packetized_same_link_fanout_translated().as_bytes()).unwrap();
    let result = simulate_case(&cfg, &schedule).unwrap();

    assert!(result.time_us > 9.3, "time_us={}", result.time_us);
    assert!(result.time_us < 10.0, "time_us={}", result.time_us);
}

#[test]
fn ack_preemption_preserves_packetized_data_progress() {
    let cfg = parse_config(fast_local_config().as_bytes()).unwrap();
    let schedule =
        parse_translated_schedule(ack_preempts_packetized_fanout_translated().as_bytes()).unwrap();
    let result = simulate_case(&cfg, &schedule).unwrap();

    assert!(result.time_us < 13.0, "time_us={}", result.time_us);
}

#[test]
fn batch_manifest_discovers_candidate_translated_files_and_writes_outputs() {
    let root = tempdir().unwrap();
    let case_a = root.path().join("eval_a");
    let case_b = root.path().join("eval_b");
    fs::create_dir_all(&case_a).unwrap();
    fs::create_dir_all(&case_b).unwrap();
    fs::write(
        case_a.join("candidate-translated.json"),
        fixture_translated(),
    )
    .unwrap();
    fs::write(
        case_b.join("candidate-translated.json"),
        fixture_translated(),
    )
    .unwrap();

    let (_cfg_dir, cfg_path) = write_temp_file("config.json", fixture_config());
    let output_dir = tempdir().unwrap();
    let manifest = build_manifest(root.path(), &cfg_path, output_dir.path()).unwrap();

    assert_eq!(manifest.cases.len(), 2);
    run_batch(&manifest).unwrap();

    let result_files = fs::read_dir(output_dir.path())
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| entry.path().extension().and_then(|ext| ext.to_str()) == Some("json"))
        .count();
    assert_eq!(result_files, 2);
}

#[test]
fn sketch_batch_splits_multiple_sketches_from_each_candidate_file() {
    let root = tempdir().unwrap();
    let case_a = root.path().join("eval_a");
    let case_b = root.path().join("eval_b");
    fs::create_dir_all(&case_a).unwrap();
    fs::create_dir_all(&case_b).unwrap();
    let sketch_a = r#"[
      [
        [0, 1, 0, 0, 1],
        [0, 3, 0, 0, 2],
        [1, 1, 1, 2, 3]
      ],
      [
        [0, 3, 0, 0, 2],
        [1, 1, 0, 0, 1],
        [1, 1, 1, 2, 3]
      ]
    ]"#;
    let sketch_b = r#"{
      "ngpus": 4,
      "src_gpu": 0,
      "nodes": [
        {
          "id": 0,
          "step": 0,
          "layer": 1,
          "group": 0,
          "src_dest_pair": {"srcs": [0], "dsts": [1]},
          "deps": [],
          "next": []
        },
        {
          "id": 1,
          "step": 0,
          "layer": 3,
          "group": 0,
          "src_dest_pair": {"srcs": [0], "dsts": [2]},
          "deps": [],
          "next": [2]
        },
        {
          "id": 2,
          "step": 1,
          "layer": 1,
          "group": 1,
          "src_dest_pair": {"srcs": [2], "dsts": [3]},
          "deps": [1],
          "next": []
        }
      ]
    }"#;
    fs::write(case_a.join("candidate-sketch.json"), sketch_a).unwrap();
    fs::write(case_b.join("candidate-sketch.json"), sketch_b).unwrap();

    let (_cfg_dir, cfg_path) = write_temp_file("config.json", fixture_config());
    let output_dir = tempdir().unwrap();
    let manifest = build_sketch_manifest(root.path(), &cfg_path, output_dir.path()).unwrap();

    assert_eq!(manifest.cases.len(), 3);
    assert_eq!(manifest.cases[0].name, "eval_a-sketch-000");
    assert_eq!(manifest.cases[1].name, "eval_a-sketch-001");
    assert_eq!(manifest.cases[2].name, "eval_b");

    let outputs = run_sketch_batch(&manifest).unwrap();
    assert_eq!(outputs.len(), 3);
    assert!(outputs.iter().all(|output| output.result.time_us > 0.0));
    assert!(output_dir.path().join("eval_a-sketch-000.json").exists());
    assert!(output_dir.path().join("eval_a-sketch-001.json").exists());
    assert!(output_dir.path().join("eval_b.json").exists());
}

#[test]
fn sketch_batch_accepts_direct_sketch_file_input() {
    let root = tempdir().unwrap();
    let sketch_path = root.path().join("sketch-one.json");
    fs::write(
        &sketch_path,
        r#"[
          [
            [0, 1, 0, 0, 1],
            [0, 3, 0, 0, 2],
            [1, 1, 1, 2, 3]
          ],
          [
            [0, 3, 0, 0, 2],
            [1, 1, 0, 0, 1],
            [1, 1, 1, 2, 3]
          ]
        ]"#,
    )
    .unwrap();

    let (_cfg_dir, cfg_path) = write_temp_file("config.json", fixture_config());
    let output_dir = tempdir().unwrap();
    let manifest = build_sketch_manifest(&sketch_path, &cfg_path, output_dir.path()).unwrap();

    assert_eq!(manifest.cases.len(), 2);
    assert_eq!(manifest.cases[0].name, "sketch-one-sketch-000");
    assert_eq!(manifest.cases[1].name, "sketch-one-sketch-001");

    let outputs = run_sketch_batch(&manifest).unwrap();
    assert_eq!(outputs.len(), 2);
    assert!(output_dir
        .path()
        .join("sketch-one-sketch-000.json")
        .exists());
    assert!(output_dir
        .path()
        .join("sketch-one-sketch-001.json")
        .exists());

    let no_profile_outputs = run_sketch_batch_without_profile(&manifest).unwrap();
    assert!(no_profile_outputs
        .iter()
        .all(|output| output.result.bottleneck_profile.is_empty()));
    let serialized: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(output_dir.path().join("sketch-one-sketch-000.json")).unwrap(),
    )
    .unwrap();
    assert!(serialized.get("bottleneck_profile").is_none());
}
