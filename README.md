# HW2: A Robot Navigation Framework

Student ID: **B123245028**

This submission includes the filtered map, ten planner-generated RDF records,
planning source, SHACL feasibility rules and the English report.

## Reproducing the results

Use the supplied `hw2` scaffold from course commit
`9ec6d2903f45a854e66b07c0d294186c96082488`. Copy the contents of
`B123245028_hw2/` into its `hw2/` directory. Keep the supplied scene utilities,
test cases, semantic scan, ontology schema, structural rules and verifier.
Use the course Habitat environment and Replica apartment scene;
`requirements.txt` lists the tested Python dependencies.

To verify the included map and records:

```bash
cd physicalai26-hw/hw2
python part2_verification/main.py --no-draw
```

To regenerate the map and all ten planning records before verification:

```bash
python part1_planning/map_processor.py
python part1_planning/main.py --seed 0
python part2_verification/main.py --no-draw
```

The shared settings are 0.22 m obstacle clearance, 0.35 m RRT steps,
20% goal sampling and seed 0, with a separate random stream for each case.
Goal selection uses the semantic scan and map. Every evaluated candidate is
recorded before SHACL validation, including rejected edges. Records use
N-Triples syntax, a valid subset of Turtle that preserves double precision.

The supplied verifier passes all four visible checks in all ten cases, with
zero collisions and a largest reported final object distance of 0.77 m.
See `report.pdf` for the method, experiments, all ten routes and limitations.
