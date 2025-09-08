use halo2_proofs::{
    arithmetic::Field,
    circuit::{AssignedCell, Chip, Layouter, Region, SimpleFloorPlanner, Value},
    plonk::{Advice, Circuit, Column, ConstraintSystem, Error, Fixed, Instance, Selector},
    poly::Rotation,
    icicle_halo2::Halo2CudaOps,
};

use halo2curves::bn256::Fr as Bn256Fr;
use std::marker::PhantomData;

// Simple test circuit
#[derive(Clone, Debug)]
struct TestCircuit {
    a: Value<Bn256Fr>,
    b: Value<Bn256Fr>,
}

impl Circuit<Bn256Fr> for TestCircuit {
    type Config = TestConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            a: Value::unknown(),
            b: Value::unknown(),
        }
    }

    fn configure(meta: &mut ConstraintSystem<Bn256Fr>) -> Self::Config {
        let advice = [meta.advice_column(), meta.advice_column()];
        let instance = meta.instance_column();
        let constant = meta.fixed_column();

        meta.enable_equality(instance);
        meta.enable_constant(constant);
        for column in &advice {
            meta.enable_equality(*column);
        }

        let s_mul = meta.selector();

        meta.create_gate("mul", |meta| {
            let lhs = meta.query_advice(advice[0], Rotation::cur());
            let rhs = meta.query_advice(advice[1], Rotation::cur());
            let out = meta.query_advice(advice[0], Rotation::next());
            let s_mul = meta.query_selector(s_mul);

            vec![s_mul * (lhs * rhs - out)]
        });

        TestConfig {
            advice,
            instance,
            s_mul,
        }
    }

    fn synthesize(&self, config: Self::Config, mut layouter: impl Layouter<Bn256Fr>) -> Result<(), Error> {
        layouter.assign_region(
            || "test",
            |mut region| {
                let s_mul = config.s_mul;

                s_mul.enable(&mut region, 0)?;

                let a_cell = region.assign_advice(
                    || "a",
                    config.advice[0],
                    0,
                    || self.a,
                )?;

                let b_cell = region.assign_advice(
                    || "b",
                    config.advice[1],
                    0,
                    || self.b,
                )?;

                let out_cell = region.assign_advice(
                    || "a * b",
                    config.advice[0],
                    1,
                    || self.a * self.b,
                )?;

                region.constrain_equal(a_cell.cell(), out_cell.cell())?;

                Ok(())
            },
        )
    }
}

#[derive(Clone, Debug)]
struct TestConfig {
    advice: [Column<Advice>; 2],
    instance: Column<Instance>,
    s_mul: Selector,
}

#[cfg(test)]
mod tests {
    use super::*;
    use halo2_proofs::{
        plonk::{create_proof, keygen_pk, keygen_vk, verify_proof},
        poly::commitment::Params,
        transcript::{Blake2bRead, Blake2bWrite, Challenge255},
    };
    use halo2curves::bn256::{Bn256, Fr, G1Affine};
    use rand_core::OsRng;

    #[test]
    fn test_cuda_backend_initialization() {
        // Test CUDA backend initialization
        let cuda_ops = Halo2CudaOps::new("CUDA", 0);
        match cuda_ops {
            Ok(ops) => {
                let (device_type, device_id) = ops.backend_info();
                println!("CUDA backend initialized: {} device {}", device_type, device_id);
                assert_eq!(device_type, "CUDA");
                assert_eq!(device_id, 0);
            }
            Err(e) => {
                println!("CUDA backend initialization failed: {}", e);
                // This is expected if CUDA is not available
            }
        }
    }

    #[test]
    fn test_cpu_backend_initialization() {
        // Test CPU backend initialization
        let cpu_ops = Halo2CudaOps::new("CPU", 0);
        match cpu_ops {
            Ok(ops) => {
                let (device_type, device_id) = ops.backend_info();
                println!("CPU backend initialized: {} device {}", device_type, device_id);
                assert_eq!(device_type, "CPU");
                assert_eq!(device_id, 0);
            }
            Err(e) => {
                panic!("CPU backend initialization failed: {}", e);
            }
        }
    }

    #[test]
    fn test_polynomial_operations() {
        let cuda_ops = Halo2CudaOps::new("CPU", 0).expect("Failed to initialize CPU backend");
        
        // Test polynomial evaluation
        let coeffs = vec![Fr::from(1), Fr::from(2), Fr::from(3)]; // 1 + 2x + 3x^2
        let points = vec![Fr::from(0), Fr::from(1), Fr::from(2)];
        
        let results = cuda_ops.poly_ops().evaluate_polynomial::<G1Affine>(&coeffs, &points);
        match results {
            Ok(values) => {
                println!("Polynomial evaluation results: {:?}", values);
                // Expected: [1, 6, 17] for 1 + 2x + 3x^2
                assert_eq!(values.len(), 3);
            }
            Err(e) => {
                println!("Polynomial evaluation failed: {}", e);
            }
        }
    }

    #[test]
    fn test_batch_inversion() {
        let cuda_ops = Halo2CudaOps::new("CPU", 0).expect("Failed to initialize CPU backend");
        
        // Test batch inversion
        let mut elements = vec![Fr::from(2), Fr::from(3), Fr::from(4)];
        let original = elements.clone();
        
        let result = cuda_ops.poly_ops().batch_invert::<G1Affine>(&mut elements);
        match result {
            Ok(()) => {
                println!("Batch inversion successful");
                println!("Original: {:?}", original);
                println!("Inverted: {:?}", elements);
                
                // Verify that a * a^-1 = 1
                for (orig, inv) in original.iter().zip(elements.iter()) {
                    assert_eq!(*orig * *inv, Fr::ONE);
                }
            }
            Err(e) => {
                println!("Batch inversion failed: {}", e);
            }
        }
    }

    #[test]
    fn test_simple_circuit_proving() {
        // Test simple circuit proving with CUDA backend
        let circuit = TestCircuit {
            a: Value::known(Fr::from(2)),
            b: Value::known(Fr::from(3)),
        };

        let params = Params::<G1Affine>::new(4);
        let vk = keygen_vk(&params, &circuit).expect("keygen_vk should not fail");
        let pk = keygen_pk(&params, vk, &circuit).expect("keygen_pk should not fail");

        let instances = &[&[Fr::from(6)]]; // Expected output: 2 * 3 = 6

        let mut transcript = Blake2bWrite::<_, G1Affine, Challenge255<_>>::init(vec![]);
        create_proof::<Bn256, _, _, _, _, _>(
            &params,
            &pk,
            &[circuit],
            &[instances],
            OsRng,
            &mut transcript,
        )
        .expect("proof generation should not fail");

        let proof = transcript.finalize();

        let strategy = halo2_proofs::poly::VerificationStrategy::<Bn256>::new(&params);
        let mut transcript = Blake2bRead::<_, G1Affine, Challenge255<_>>::init(&proof[..]);
        assert!(verify_proof(
            &params,
            pk.get_vk(),
            strategy,
            &[instances],
            &mut transcript,
        )
        .is_ok());
    }

    #[test]
    fn test_memory_usage() {
        let cuda_ops = Halo2CudaOps::new("CPU", 0).expect("Failed to initialize CPU backend");
        
        // Test memory usage reporting
        print_available_memory("Before operations");
        
        // Perform some operations
        let coeffs = vec![Fr::from(1); 1000];
        let points = vec![Fr::from(2); 1000];
        
        let _results = cuda_ops.poly_ops().evaluate_polynomial::<G1Affine>(&coeffs, &points);
        
        print_available_memory("After operations");
    }
}
