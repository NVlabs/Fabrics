"""Quick test to verify per-body-part collision sphere index mapping."""
from fabrics_sim.fabrics.global_fabric import GlobalFabric
from fabrics_sim.utils.utils import initialize_warp

initialize_warp('0')

for robot in ['kuka_allegro', 'rizon4s_sharpa']:
    print(f'\n=== {robot} ===')
    fabric = GlobalFabric(robot + '.yaml', 1, 'cuda:0', 1./60.)

    print(f'Total collision spheres: {fabric.num_collision_spheres}')

    all_mapped = set()
    for bp in fabric.body_parts:
        name = bp['name']
        indices = fabric.get_sphere_indices_for_body_part(name)
        print(f'\n{name} ({bp["type"]}) - {len(indices)} spheres:')
        for i in indices:
            print(f'  [{i}] {fabric.collision_sphere_frames[i]}')
        all_mapped.update(indices)

    # Check overlap and coverage
    all_spheres = set(range(fabric.num_collision_spheres))
    unmapped = all_spheres - all_mapped
    print(f'\nUnmapped spheres: {len(unmapped)}')
    if unmapped:
        for i in sorted(unmapped):
            print(f'  [{i}] {fabric.collision_sphere_frames[i]}')

    # Verify no overlap between body parts
    for i, bp1 in enumerate(fabric.body_parts):
        for bp2 in fabric.body_parts[i+1:]:
            s1 = set(fabric.get_sphere_indices_for_body_part(bp1['name']))
            s2 = set(fabric.get_sphere_indices_for_body_part(bp2['name']))
            overlap = s1 & s2
            if overlap:
                print(f'WARNING: Overlap between {bp1["name"]} and {bp2["name"]}: {overlap}')

    # Test weights
    weights = fabric.create_sphere_repulsion_weights()
    print(f'\nWeights shape: {weights.shape}')
    assert weights.shape == (1, fabric.num_collision_spheres)
    assert (weights == 1.0).all()
    print('Weights OK')

print('\nAll tests passed!')
