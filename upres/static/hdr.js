// Shows clips in HDR. Browsers and graphics drivers disagree about how bright HDR video is, so
// these clips are labelled as ordinary video, whose numbers arrive as they are. What they mean is worked out here.

const SHADER = /* wgsl */`
struct Draw {
  place: vec4f,     // where the picture goes: left, top, width, height, in pixels of the canvas
  canvas: vec2f,
  half: f32,        // 0 for the upper picture of the clip, 0.5 for the lower one
  hybrid: f32,      // 1 for hybrid log-gamma, 0 for PQ
};
@group(0) @binding(0) var<uniform> draw: Draw;
@group(0) @binding(1) var film: texture_2d<f32>;
@group(0) @binding(2) var smooth_: sampler;
@group(0) @binding(3) var sharp: sampler;

@vertex fn corner(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4 - 1, f32(i >> 1u) * 4 - 1, 0, 1);
}

// Light as a multiple of the white of ordinary video, which is 203 nits.
fn light(code: vec3f) -> vec3f {
  let c = clamp(code, vec3f(0), vec3f(1));
  if (draw.hybrid > 0.5) {
    let scene = select((exp((c - 0.55991073) / 0.17883277) + 0.28466892) / 12, c * c / 3, c <= vec3f(0.5));
    let y = max(dot(scene, vec3f(0.2627, 0.6780, 0.0593)), 1e-6);
    return scene * pow(y, 0.2) * 1000 / 203;
  }
  let p = pow(c, vec3f(1 / 78.84375));
  return pow(max(p - 0.8359375, vec3f(0)) / (18.8515625 - 18.6875 * p), vec3f(1 / 0.1593017578125)) * 10000 / 203;
}

@fragment fn color(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let size = vec2f(textureDimensions(film)) * vec2f(1, 0.5);
  let step = size / draw.place.zw;                  // pixels of the clip in one of the screen
  let place = (at.xy - draw.place.xy) * step;
  let taps = clamp(vec2i(ceil(step)), vec2i(1), vec2i(4));
  var sum = vec3f(0);
  for (var j = 0; j < taps.y; j++) {
    for (var i = 0; i < taps.x; i++) {
      let shift = (vec2f(f32(i), f32(j)) + 0.5) / vec2f(taps) - 0.5;
      // Stay half a pixel inside, or the other picture shines through at the edge.
      let p = clamp(place + shift * step, vec2f(0.5), size - 0.5) / size * vec2f(1, 0.5) + vec2f(0, draw.half);
      if (step.x < 0.334) { sum += light(textureSampleLevel(film, sharp, p, 0).rgb); }
      else { sum += light(textureSampleLevel(film, smooth_, p, 0).rgb); }
    }
  }
  let wide = sum / f32(taps.x * taps.y);
  // BT.2020 to the colors of the canvas. What it cannot name becomes negative, which is allowed.
  let rgb = vec3f(dot(wide, vec3f(1.660491, -0.587641, -0.072850)),
                  dot(wide, vec3f(-0.124550, 1.132900, -0.008349)),
                  dot(wide, vec3f(-0.018151, -0.100579, 1.118730)));
  let a = abs(rgb);
  return vec4f(sign(rgb) * select(1.055 * pow(a, vec3f(1 / 2.4)) - 0.055, a * 12.92, a <= vec3f(0.0031308)), 1);
}`;

let device = null, pipeline, samplers;

/** Get the graphics card ready. False if it cannot show HDR this way. */
export async function prepare() {
  if (device) return true;
  try {
    const card = await (await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" }))?.requestDevice();
    if (!card) return false;
    const module = card.createShaderModule({ code: SHADER });
    pipeline = await card.createRenderPipelineAsync({ layout: "auto", vertex: { module }, fragment: { module, targets: [{ format: "rgba16float" }] } });
    samplers = ["linear", "nearest"].map((filter) => card.createSampler({ magFilter: filter, minFilter: filter }));
    card.lost.then(() => { if (device === card) device = null; });
    device = card;
    return true;
  } catch (e) {
    console.warn("HDR clips cannot be shown:", e);
    return false;
  }
}

/** A canvas for one clip. ``hybrid`` says that it uses hybrid log-gamma. */
export class HdrView {
  constructor(video, hybrid) {
    this.video = video;
    this.hybrid = hybrid;
    this.canvas = document.createElement("canvas");
    this.context = this.canvas.getContext("webgpu");
    this.device = device;
    this.context.configure({ device, format: "rgba16float", colorSpace: "srgb", alphaMode: "premultiplied", toneMapping: { mode: "extended" } });
    this.buffers = [0, 1].map(() => device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
  }

  /** ``pictures`` are up to two of { after, x, y, w, h, from, to }, in pixels of the canvas. */
  draw(width, height, pictures) {
    if (this.device !== device || this.video.readyState < 2) return;
    if (this.canvas.width !== width || this.canvas.height !== height) Object.assign(this.canvas, { width, height });
    const size = [this.video.videoWidth, this.video.videoHeight], work = device.createCommandEncoder();
    this.film ??= device.createTexture({ size, format: "rgba16float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    this.fetch(size);
    const pass = work.beginRenderPass({ colorAttachments: [{ view: this.context.getCurrentTexture().createView(), loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 0] }] });
    pass.setPipeline(pipeline);
    pictures.forEach(({ after, x, y, w, h, from, to }, i) => {
      const left = Math.max(0, Math.round(Math.max(x, from))), right = Math.min(width, Math.round(Math.min(x + w, to)));
      const top = Math.max(0, Math.round(y)), bottom = Math.min(height, Math.round(y + h));
      if (right <= left || bottom <= top) return;
      device.queue.writeBuffer(this.buffers[i], 0, new Float32Array([x, y, w, h, width, height, after ? 0.5 : 0, this.hybrid ? 1 : 0]));
      pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.buffers[i] } }, { binding: 1, resource: this.film.createView() },
        { binding: 2, resource: samplers[0] }, { binding: 3, resource: samplers[1] }] }));
      pass.setScissorRect(left, top, right - left, bottom - top);
      pass.draw(3);
    });
    pass.end();
    device.queue.submit([work.finish()]);
  }

  fetch(size) {
    const into = { texture: this.film, colorSpace: "srgb" };
    try {
      return device.queue.copyExternalImageToTexture({ source: this.video }, into, size);
    } catch {
      this.still ??= new OffscreenCanvas(...size).getContext("2d");      // some drivers cannot. This loses a little precision.
    }
    this.still.drawImage(this.video, 0, 0);
    device.queue.copyExternalImageToTexture({ source: this.still.canvas }, into, size);
  }

  close() {
    for (const buffer of this.buffers) buffer.destroy();
    this.film?.destroy();
    this.context.unconfigure();
  }
}
