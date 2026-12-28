#![cfg(feature = "metal")]

use hanzo_ml::{Device, Result, Tensor};

/// Large enough that one draw runs on many thread groups, which the GPU starts one after another.
const N: usize = 1 << 22;

fn draws_again(draw: impl Fn(&Device) -> Result<Tensor>) -> Result<()> {
    let device = Device::new_metal(0)?;
    let seeded = || -> Result<Vec<f32>> {
        device.set_seed(7)?;
        draw(&device)?.to_vec1()
    };
    let first = seeded()?;
    for again in 1..8 {
        let next = seeded()?;
        let moved = first.iter().zip(&next).filter(|(a, b)| a != b).count();
        assert_eq!(moved, 0, "draw {again} of seed 7");
    }
    let following: Vec<f32> = draw(&device)?.to_vec1()?;
    assert!(following != first, "the seed must move on after a draw");
    Ok(())
}

#[test]
fn a_seed_gives_the_same_uniform_numbers() -> Result<()> {
    draws_again(|d| Tensor::rand(0f32, 1.0, N, d))
}

#[test]
fn a_seed_gives_the_same_normal_numbers() -> Result<()> {
    draws_again(|d| Tensor::randn(0f32, 1.0, N, d))
}
