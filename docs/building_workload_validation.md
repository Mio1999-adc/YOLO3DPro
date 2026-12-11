# Building workload validation

The preserved original workload contains three buildings, two floors per building, 16 components per building and seven stages per split. Each split contains one distinct building. Component classes are columns, beams, walls and slabs, represented by boxes. The generated stages are 0, 10, 30, 50, 70, 90 and 100 percent under summed-component-volume accounting.

`validate_building_dataset.py` verifies referenced JSON/NPZ files, component IDs, metre frames, rigid transforms, closed-mesh volumes, label consistency and building-ID split separation. It does not establish geometry-template independence, sensor realism, missing annotation masks or visibility correctness. Current observations use surface sampling and 1 mm Gaussian noise. Occlusion and density variation are not comprehensively represented in this workload.
