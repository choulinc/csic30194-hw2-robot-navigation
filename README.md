# HW2: Robot Navigation

![Robot navigation with planned route and camera view](media/navigation.gif)

RRT planning with SHACL validation. The animation follows a verified route
to a sofa, with the travelled path beside the robot's camera view.

All **10 test cases pass**, with **zero collisions**. The largest final distance
to the target object is **0.77 m**.

[Report](report.pdf) and [video](media/navigation.mp4).

## Run

Copy these files into the [course template](https://github.com/HCIS-Lab/physicalai26-hw/tree/main/hw2)'s
`hw2/` directory. Use the course Habitat-Sim environment and Replica scene.

Verify the included map and planning records:

```bash
python part2_verification/main.py --no-draw
```

To regenerate the map and routes first:

```bash
python part1_planning/map_processor.py
python part1_planning/main.py --seed 0
python part2_verification/main.py --no-draw
```
