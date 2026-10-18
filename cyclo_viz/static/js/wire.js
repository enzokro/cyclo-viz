// Decode the server's binary frames: [u32 header length][JSON header][raw float32 arrays].
// Arrays become zero-copy Float32Array views; complex arrays are interleaved (re, im).

const decoder = new TextDecoder();

export function decode(buf) {
  const dv = new DataView(buf);
  const hlen = dv.getUint32(0, true);
  const header = JSON.parse(decoder.decode(new Uint8Array(buf, 4, hlen)));
  const base = 4 + hlen;
  const arrays = {};
  for (const [name, s] of Object.entries(header.arrays)) {
    const n = s.shape.reduce((a, b) => a * b, 1);
    arrays[name] = { data: new Float32Array(buf, base + s.offset, n), shape: s.shape, complex: s.complex };
  }
  return { type: header.type, meta: header.meta, arrays };
}
