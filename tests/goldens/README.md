# Fabric behavior reference updates

`fabric_behavior_goldens.json` pins parser, kinematics, dynamics and random-state
collision probes for Franka, Kuka-Allegro, Droid and Rizon-Sharpa. Regenerate a
robot's entry only for a reviewed, intentional behavior change:

```bash
PYTHONPATH=.:src python tests/goldens/generate_fabric_goldens.py --robots <robot> --output /tmp/reference.json
```

The separately runtime-qualified archives under `fabric_steps/` and
`usd_behavior/` are documented in their own READMEs.
