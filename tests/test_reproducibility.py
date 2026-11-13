from benchpress.utilities.backends.flexible_backend import FlexibleBackend


def test_synthetic_target_properties_are_repeatable():
    first = FlexibleBackend(4, "linear")
    second = FlexibleBackend(4, "linear")
    for operation in first.target.operation_names:
        assert first.target[operation].keys() == second.target[operation].keys()
        for qubits, properties in first.target[operation].items():
            other = second.target[operation][qubits]
            if properties is not None:
                assert (properties.duration, properties.error) == (
                    other.duration,
                    other.error,
                )
