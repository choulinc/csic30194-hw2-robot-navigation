import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import paths
from testcase import select_cases
from part1_planning.planner import (PlanningMap,load_rules,plan,
                                    GoalSelectionError,record_goal_failure)


def main():
    parser = argparse.ArgumentParser(
        description="Plan each test case under the rules, and record every "
                    "candidate the search considered.")
    parser.add_argument("--case", default=None,
                        help="Test case id to plan (default: every case).")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seeds each case's sampler, so a run can be repeated "
                             "(default: 0).")
    parser.add_argument("--part1-output", default=paths.PART1_OUTPUT,
                        help=f"Folder holding {paths.MAP_NAME}, and where each case's "
                             f"{paths.RECORD_NAME} is written "
                             f"(default: {paths.PART1_OUTPUT}).")
    parser.add_argument("--step-size",type=float,default=.35,
                        help="Maximum RRT extension in metres (default: 0.35).")
    parser.add_argument("--goal-bias",type=float,default=.20)
    parser.add_argument("--max-iterations",type=int,default=10000)
    parser.add_argument("--rules",default=paths.ONTOLOGY_RULES,
                        help="SHACL feasibility file; use separate output folders for comparisons.")
    args = parser.parse_args()
    if args.step_size<=0 or not 0<=args.goal_bias<=1 or args.max_iterations<1:
        parser.error('Use a positive step size/iteration count and bias in [0,1].')

    rules, clearance = load_rules(args.rules)

    map_path = os.path.join(args.part1_output, paths.MAP_NAME)
    if not os.path.exists(map_path):
        print(f"{map_path} not found -- run process-map first.")
        sys.exit(1)

    planning_map = PlanningMap(map_path, clearance)
    for case in select_cases(paths.TESTCASES, args.case):
        # Seeded per case, so planning one case alone repeats the batch exactly.
        rng = random.Random(f"{args.seed}:{case.id}")
        os.makedirs(os.path.join(args.part1_output, case.id), exist_ok=True)
        record_path = os.path.join(args.part1_output, case.id, paths.RECORD_NAME)
        try:
            stats = plan(case, planning_map, rng, record_path, rules,
                         args.step_size,args.goal_bias,args.max_iterations,args.seed)
        except GoalSelectionError as problem:
            stats = record_goal_failure(case,record_path,problem)
        print(f"{case.id}: success={stats['success']}; "
              f"{stats['candidate_edges']} candidates, {stats['tree_edges']} accepted; "
              f"path={stats['path_length_m']:.2f} m, {stats['planning_time_s']:.2f} s", flush=True)
    
        print(f"{case.id} -> {record_path}" if os.path.exists(record_path)
              else f"{case.id}: nothing was written to {record_path}")


if __name__ == "__main__":
    main()
