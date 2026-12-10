// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

//! Image viewer for displaying inference results.

use image::DynamicImage;
use minifb::{Key, Window, WindowOptions};

use crate::error::{InferenceError, Result};

/// A simple image viewer using minifb.
pub struct Viewer {
    window: Window,
    /// Window width
    pub width: usize,
    /// Window height
    pub height: usize,
    buffer: Vec<u32>,
}

impl Viewer {
    /// Create a new viewer window.
    ///
    /// # Arguments
    ///
    /// * `title` - Title of the window.
    /// * `width` - Window width in pixels.
    /// * `height` - Window height in pixels.
    ///
    /// # Returns
    ///
    /// * A new `Viewer` instance.
    ///
    /// # Errors
    ///
    /// Returns an error if the window creation fails.
    pub fn new(title: &str, width: usize, height: usize) -> Result<Self> {
        let mut window = Window::new(
            title,
            width,
            height,
            WindowOptions {
                resize: false,
                ..WindowOptions::default()
            },
        )
        .map_err(|e| InferenceError::VisualizerError(format!("{e:?}")))?;

        // Limit update rate
        window.set_target_fps(60);

        Ok(Self {
            window,
            width,
            height,
            buffer: Vec::new(),
        })
    }

    /// Check whether the window is still open and neither quit key is pressed.
    fn is_active(&self) -> bool {
        self.window.is_open()
            && !self.window.is_key_down(Key::Escape)
            && !self.window.is_key_down(Key::Q)
    }

    /// Update the window with a new image.
    ///
    /// The image is resized to fit the window if necessary.
    ///
    /// # Arguments
    ///
    /// * `image` - The image to display.
    ///
    /// # Returns
    ///
    /// * `true` if the window is open and updated, `false` if closed or escape key pressed.
    ///
    /// # Errors
    ///
    /// Returns an error if the window update fails.
    pub fn update(&mut self, image: &DynamicImage) -> Result<bool> {
        if !self.is_active() {
            return Ok(false);
        }

        let (img_width, img_height) = (image.width() as usize, image.height() as usize);

        // Resize buffer if needed
        let num_pixels = img_width * img_height;
        if self.buffer.len() != num_pixels {
            self.buffer.resize(num_pixels, 0);
        }

        // Pack each pixel as the 0x00RRGGBB minifb expects, borrowing the samples of an
        // RGB8 image (annotated frames are) instead of copying them.
        let rgb = crate::preprocessing::as_rgb8(image);
        for (px, &[r, g, b]) in self.buffer.iter_mut().zip(rgb.as_raw().as_chunks::<3>().0) {
            *px = (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b);
        }

        // Update dimensions if changed
        if self.width != img_width || self.height != img_height {
            self.width = img_width;
            self.height = img_height;
        }

        self.window
            .update_with_buffer(&self.buffer, self.width, self.height)
            .map_err(|e| {
                InferenceError::VisualizerError(format!("Failed to update window: {e}"))
            })?;

        Ok(true)
    }

    /// Wait for a specified duration while keeping the window responsive.
    ///
    /// # Arguments
    ///
    /// * `duration` - Time to wait.
    ///
    /// # Returns
    ///
    /// * `true` if timeout reached, `false` if window closed or escape key pressed.
    ///
    /// # Errors
    ///
    /// Returns an error if the window update fails during the wait loop.
    pub fn wait(&mut self, duration: std::time::Duration) -> Result<bool> {
        // If buffer is empty, we can't really update, just return
        if self.buffer.is_empty() {
            return Ok(true);
        }

        let start = std::time::Instant::now();
        while start.elapsed() < duration {
            if !self.is_active() {
                return Ok(false);
            }
            // Use update_with_buffer to ensure the image persists
            // minifb handles frame limiting, so this loop won't spin 100% CPU indiscriminately
            // if limit_update_rate is set (which it is).
            self.window
                .update_with_buffer(&self.buffer, self.width, self.height)
                .map_err(|e| {
                    InferenceError::VisualizerError(format!("Failed to update window: {e}"))
                })?;
        }
        Ok(true)
    }
}
