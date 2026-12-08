// Copyright (c) 2025, Alibaba Cloud and its affiliates
// SPDX-License-Identifier: Apache-2.0

#include "Solver/MIPSolver.h"
#include "PerfModel/Type.h"
#include "PerfModel/Device.h"
#include "Solver/Vars.hpp"
#include "Solver/common.h"
#include "Sketch/common.h"
#include <memory>

inline std::mutex cnt_mutex;
namespace Solver {

int MIPSolver::num_lp_solves = 0;
int MIPSolver::num_milp_solves = 0;
std::vector<int> MIPSolver::all_nsolves, MIPSolver::all_nepoches;
std::vector<double> MIPSolver::all_epoch_duration_ns, MIPSolver::all_finish_time_ns, MIPSolver::all_epoch_probe_time, MIPSolver::all_construct_time, MIPSolver::all_solve_time;

std::shared_ptr<MIPSolver> MIPSolver::clone() {
  auto ret = std::make_shared<MIPSolver>(topo, config, mip_params);
  return ret;
}

MIPSolver::MIPSolver(std::shared_ptr<Simulation::Topology> topo, nlohmann::json& config) : AlgoSolverBase(topo, SolverConfig(config)), mip_params(config["mip_config"]) {
}

MIPSolver::MIPSolver(std::shared_ptr<Simulation::Topology> topo, SolverConfig& config, MIPParams& params): AlgoSolverBase(topo, config), mip_params(params) {
}

void MIPSolver::setSatMode() {
  model->setParam(scippp::params::LIMITS::SOLUTIONS, 1);
}

void MIPSolver::newMILPModel() {
  auto params = mip_params;
  model = std::make_shared<scippp::Model>("MILPSolver");
  model->setParam(scippp::params::LIMITS::TIME, 2 * 3600); // convert hours to seconds
  model->setParam(scippp::params::PARALLEL::MAXNTHREADS, 64);
  model->setParam(scippp::params::NUMERICS::FEASTOL, params.feasibility_tol);
  model->setParam(scippp::params::NUMERICS::DUALFEASTOL, params.optimality_tol);
  model->setParam(scippp::params::LIMITS::GAP, params.mip_gap);
  model->setParam(scippp::params::LIMITS::MAXSOL, params.solution_limit);
  model->setParam(scippp::params::LIMITS::TIME, params.time_limit_h * 3600);
  model->setParam(scippp::params::DISPLAY::VERBLEVEL, params.verbose_level);
}

void MIPSolver::newLPModel() {
  auto params = mip_params;
  model = std::make_shared<scippp::Model>("LPSolver");
  model->setParam(scippp::params::LIMITS::TIME, 2 * 3600); // convert hours to seconds
  model->setParam(scippp::params::PARALLEL::MAXNTHREADS, 64);
  model->setParam(scippp::params::NUMERICS::FEASTOL, params.feasibility_tol);
  model->setParam(scippp::params::NUMERICS::DUALFEASTOL, params.optimality_tol);
  model->setParam(scippp::params::LIMITS::GAP, params.mip_gap);
  model->setParam(scippp::params::LIMITS::MAXSOL, params.solution_limit);
  model->setParam(scippp::params::LIMITS::TIME, params.time_limit_h * 3600);
  model->setParam(scippp::params::DISPLAY::VERBLEVEL, params.verbose_level);
}

std::shared_ptr<EventSolution> MIPSolver::solveLP(LPConfig lp_config, TopoConfig topo_config) {
  auto topo_info = std::make_shared<TopoInfo>(topo, topo_config);
  auto solution = _solveLP(topo_info, lp_config);
{
  std::lock_guard<std::mutex> lock(cnt_mutex);
  LOOOG(ALGO, INFO, "LPsolve num: %d", num_lp_solves);
  // LOOOG(SOLVER, INFO, "Solution metadata: %s", solution->metatoStr().c_str());
  num_lp_solves++;
  all_nepoches.push_back(solution->nepoches);
  all_nsolves.push_back(solution->nsolves);
  all_epoch_duration_ns.push_back(solution->epoch_duration_ns);
  all_finish_time_ns.push_back(solution->finish_time_ns);
  all_epoch_probe_time.push_back(solution->epoch_probe_time);
  all_construct_time.push_back(solution->construct_time);
  all_solve_time.push_back(solution->solve_time);
}
  return extractLPEventSolution(solution, topo_info, lp_config.demand, config.chunk_size_B);
}

std::shared_ptr<EventSolution> MIPSolver::solveMILP(MILPConfig milp_config, TopoConfig topo_config) {
  auto topo_info = std::make_shared<TopoInfo>(topo, topo_config);
  
  auto solution = _solveMILP(topo_info, milp_config);
  // record metadata
{
  std::lock_guard<std::mutex> lock(cnt_mutex);
  LOOOG(ALGO, INFO, "MILPsolve #%d Finished", num_milp_solves);
  // LOOOG(SOLVER, INFO, "Solution metadata: %s", solution->metatoStr().c_str());
  num_milp_solves++;
  all_nepoches.push_back(solution->nepoches);
  all_nsolves.push_back(solution->nsolves);
  all_epoch_duration_ns.push_back(solution->epoch_duration_ns);
  all_finish_time_ns.push_back(solution->finish_time_ns);
  all_epoch_probe_time.push_back(solution->epoch_probe_time);
  all_construct_time.push_back(solution->construct_time);
  all_solve_time.push_back(solution->solve_time);
}
  return extractMILPEventSolution(solution, topo_info, milp_config.demand, config.chunk_size_B);
}

void MIPSolver::setBalanceRatio(double ratio) {
  config.balance_ratio = ratio;
}

void MIPSolver::setChunkSize(ChunkSize chunk_size) {
  config.chunk_size_B = chunk_size;
}

}// namespace Solver