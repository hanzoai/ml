//! Native feature negotiation is also the contract used by the DSL dispatcher.
//! A supported shader feature must be enabled on VkDevice before its use.
use ash::vk;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DotProduct {
    Unsupported,
    Khr,
    Core,
}

impl DotProduct {
    pub(super) fn advertised(api: u32, ext: bool) -> Self {
        if api >= vk::API_VERSION_1_3 {
            Self::Core
        } else if api >= vk::API_VERSION_1_2 && ext {
            // The prebuilt compute modules target Vulkan 1.2.
            Self::Khr
        } else {
            Self::Unsupported
        }
    }

    pub(super) fn enabled(self, feature: vk::Bool32, allowed: bool) -> Self {
        if feature == vk::TRUE && allowed {
            self
        } else {
            Self::Unsupported
        }
    }

    pub(super) fn available(self) -> bool {
        self != Self::Unsupported
    }

    pub(super) fn device_feature(
        self,
    ) -> vk::PhysicalDeviceShaderIntegerDotProductFeatures<'static> {
        vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
            .shader_integer_dot_product(self.available())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dot_product_requires_core_or_extension_and_the_feature() {
        use DotProduct::*;
        for (api, ext, expected) in [
            (vk::API_VERSION_1_1, true, Unsupported),
            (vk::API_VERSION_1_2, false, Unsupported),
            (vk::API_VERSION_1_2, true, Khr),
            (vk::API_VERSION_1_3, false, Core),
            (vk::API_VERSION_1_3, true, Core),
        ] {
            let advertised = DotProduct::advertised(api, ext);
            assert_eq!(advertised, expected);
            for (bit, opt_in) in [(vk::FALSE, true), (vk::TRUE, false), (vk::TRUE, true)] {
                let mode = advertised.enabled(bit, opt_in);
                let expected = if bit == vk::TRUE && opt_in {
                    expected
                } else {
                    Unsupported
                };
                assert_eq!(mode, expected);
                assert_eq!(
                    mode.device_feature().shader_integer_dot_product != 0,
                    expected != Unsupported
                );
            }
        }
    }
}
