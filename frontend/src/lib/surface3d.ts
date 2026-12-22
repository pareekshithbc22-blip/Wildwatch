/** Minimal WebGL renderer for a height-field surface. Plain WebGL 1, so no 3D library is needed. */
import { viridis } from './colormap'

export interface View { yaw: number; pitch: number; zoom: number }
export type Vec3 = [number, number, number]
type Mat4 = Float32Array

/** Size of the plot box: time, loudness, frequency. */
export const BOX = { x: 2.4, y: 0.8, z: 1.5 }

const VERT = `
attribute vec3 pos; attribute vec3 normal; attribute vec3 color;
uniform mat4 mvp; varying vec3 c;
void main() {
  float light = 0.62 + 0.38 * max(0.0, dot(normalize(normal), normalize(vec3(-0.35, 0.85, 0.4))));
  c = color * light;
  gl_Position = mvp * vec4(pos, 1.0);
}`
const FRAG = `precision mediump float; varying vec3 c; void main() { gl_FragColor = vec4(c, 1.0); }`

export const pointAt = (ti: number, fi: number, amp: number, nt: number, nf: number): Vec3 =>
  [(ti / (nt - 1) - 0.5) * BOX.x, (amp - 0.5) * BOX.y, (0.5 - fi / (nf - 1)) * BOX.z]

/** Column-major model-view-projection matrix of a camera circling the plot box. */
export function matrix(v: View, aspect: number): Mat4 {
  const dist = 3.6 / v.zoom
  const cy = Math.cos(v.yaw), sy = Math.sin(v.yaw), cp = Math.cos(v.pitch), sp = Math.sin(v.pitch)
  const f = 1 / Math.tan(0.36), near = 0.1, far = 20
  // On a narrow card the box is kept inside the width instead of the height.
  const fy = f * Math.min(1, aspect / 1.5), fx = fy / aspect
  const a = (far + near) / (near - far), b = (2 * far * near) / (near - far)
  const r0 = [cy, 0, -sy], r1 = [-sp * sy, cp, -sp * cy], r2 = [cp * sy, sp, cp * cy]
  const m = new Float32Array(16)
  for (let i = 0; i < 3; i++) {
    m[i * 4] = fx * r0[i]; m[i * 4 + 1] = fy * r1[i]; m[i * 4 + 2] = a * r2[i]; m[i * 4 + 3] = -r2[i]
  }
  m[14] = -a * dist + b; m[15] = dist
  return m
}

/** Position in the canvas as fractions of its size, plus depth (smaller is nearer). */
export function project(m: Mat4, [x, y, z]: Vec3): { x: number; y: number; depth: number } {
  const w = m[3] * x + m[7] * y + m[11] * z + m[15]
  return {
    x: ((m[0] * x + m[4] * y + m[8] * z + m[12]) / w + 1) / 2,
    y: (1 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / w) / 2,
    depth: w,
  }
}

/** Colours of a surface. The default is the one for recorded sound. */
export interface Look { palette: (t: number) => [number, number, number]; background: Vec3 }
const SOUND: Look = { palette: viridis, background: [0.024, 0.125, 0.086] }

export interface Surface { draw: (view: View) => void; dispose: () => void }

/** Returns null when WebGL is unavailable, so the caller can show the 2D view. */
export function createSurface(canvas: HTMLCanvasElement, amp: number[][], look: Look = SOUND): Surface | null {
  const gl = canvas.getContext('webgl', { antialias: true, preserveDrawingBuffer: true })
  if (!gl) return null
  const nt = amp.length, nf = amp[0].length, n = nt * nf
  const program = gl.createProgram()!
  for (const [type, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]] as const) {
    const s = gl.createShader(type)!
    gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(program, s)
  }
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return null
  gl.useProgram(program)

  const pos = new Float32Array(n * 3), normal = new Float32Array(n * 3), color = new Float32Array(n * 3)
  const at = (t: number, f: number) => amp[Math.max(0, Math.min(nt - 1, t))][Math.max(0, Math.min(nf - 1, f))]
  for (let t = 0; t < nt; t++) for (let f = 0; f < nf; f++) {
    const o = (t * nf + f) * 3
    pos.set(pointAt(t, f, amp[t][f], nt, nf), o)
    const dx = ((at(t + 1, f) - at(t - 1, f)) * BOX.y * (nt - 1)) / (2 * BOX.x)
    const dz = (-(at(t, f + 1) - at(t, f - 1)) * BOX.y * (nf - 1)) / (2 * BOX.z)
    normal.set([-dx, 1, -dz], o)
    color.set(look.palette(amp[t][f]).map((v) => v / 255), o)
  }
  const index = new Uint16Array((nt - 1) * (nf - 1) * 6)
  let k = 0
  for (let t = 0; t < nt - 1; t++) for (let f = 0; f < nf - 1; f++) {
    const a = t * nf + f
    index.set([a, a + nf, a + 1, a + 1, a + nf, a + nf + 1], k); k += 6
  }
  const buffers = [['pos', pos], ['normal', normal], ['color', color]].map(([name, data]) => {
    const b = gl.createBuffer()
    gl.bindBuffer(gl.ARRAY_BUFFER, b)
    gl.bufferData(gl.ARRAY_BUFFER, data as Float32Array, gl.STATIC_DRAW)
    const loc = gl.getAttribLocation(program, name as string)
    gl.enableVertexAttribArray(loc)
    gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0)
    return b
  })
  const ib = gl.createBuffer()
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib)
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, index, gl.STATIC_DRAW)
  gl.enable(gl.DEPTH_TEST)
  const mvp = gl.getUniformLocation(program, 'mvp')

  return {
    draw(view) {
      gl.viewport(0, 0, canvas.width, canvas.height)
      gl.clearColor(...look.background, 1)
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
      gl.uniformMatrix4fv(mvp, false, matrix(view, canvas.width / canvas.height))
      gl.drawElements(gl.TRIANGLES, index.length, gl.UNSIGNED_SHORT, 0)
    },
    dispose() {
      buffers.forEach((b) => gl.deleteBuffer(b))
      gl.deleteBuffer(ib)
      gl.deleteProgram(program)
    },
  }
}
