/**
 * Qorcut-Surgical v1.0 — Clean JS / Three.js Wrapper for qorcut_next.wasm
 * Works with both jsDelivr CDN (https://cdn.jsdelivr.net/gh/sqezx3d/Test@main/) and local files.
 */

export const QORCUT_OP = Object.freeze({
  UNION: 0,
  DIFF: 1,
  DIFFERENCE: 1,
  INTERSECT: 2,
  INTERSECTION: 2,
});

export class QorcutNext {
  constructor(wasmModule) {
    this.mod = wasmModule;
  }

  /**
   * Load qorcut_next.js + qorcut_next.wasm from a base URL (default: sqezx3d/Test@main on jsDelivr).
   * @param {string} baseUrl
   * @returns {Promise<QorcutNext>}
   */
  static async load(baseUrl = 'https://cdn.jsdelivr.net/gh/sqezx3d/Test@main/') {
    const base = baseUrl.endsWith('/') ? baseUrl : baseUrl + '/';
    if (typeof window !== 'undefined' && typeof window.createQorcutNext !== 'function') {
      await new Promise((resolve, reject) => {
        const script = document.createElement('script');
        script.src = base + 'qorcut_next.js';
        script.onload = resolve;
        script.onerror = () => reject(new Error('Failed to load ' + base + 'qorcut_next.js'));
        document.head.appendChild(script);
      });
    }
    const factory = typeof createQorcutNext === 'function' ? createQorcutNext : window.createQorcutNext;
    if (typeof factory !== 'function') {
      throw new Error('createQorcutNext factory not found. Ensure qorcut_next.js is built and loaded.');
    }
    const mod = await factory({
      locateFile: (path) => base + path,
    });
    return new QorcutNext(mod);
  }

  /**
   * Run exact surgical Boolean on raw typed arrays.
   * @param {Float32Array} vertsA - [x0,y0,z0, ...]
   * @param {Uint32Array}  trisA  - [i0,i1,i2, ...]
   * @param {Float32Array} vertsB - [x0,y0,z0, ...]
   * @param {Uint32Array}  trisB  - [i0,i1,i2, ...]
   * @param {number} op           - QORCUT_OP.UNION (0) | DIFF (1) | INTERSECT (2)
   */
  booleanRaw(vertsA, trisA, vertsB, trisB, op = QORCUT_OP.DIFF) {
    const m = this.mod;
    const pVA = m._qorcut_alloc(vertsA.byteLength);
    const pTA = m._qorcut_alloc(trisA.byteLength);
    const pVB = m._qorcut_alloc(vertsB.byteLength);
    const pTB = m._qorcut_alloc(trisB.byteLength);

    try {
      m.HEAPF32.set(vertsA, pVA >> 2);
      m.HEAPU32.set(trisA, pTA >> 2);
      m.HEAPF32.set(vertsB, pVB >> 2);
      m.HEAPU32.set(trisB, pTB >> 2);

      const rc = m._qorcut_boolean(
        pVA, vertsA.length / 3, pTA, trisA.length / 3,
        pVB, vertsB.length / 3, pTB, trisB.length / 3,
        op
      );
      if (rc !== 0) {
        throw new Error(`qorcut_boolean failed with error code ${rc}`);
      }

      const vCount = m._qorcut_out_vert_count();
      const tCount = m._qorcut_out_tri_count();
      const vPtr = m._qorcut_out_verts_ptr();
      const tPtr = m._qorcut_out_tris_ptr();

      // Copy out of WASM heap so we can free internal buffers immediately (keeps 3GB Android RAM low)
      const positions = new Float32Array(vCount * 3);
      positions.set(m.HEAPF32.subarray(vPtr >> 2, (vPtr >> 2) + vCount * 3));

      const indices = new Uint32Array(tCount * 3);
      indices.set(m.HEAPU32.subarray(tPtr >> 2, (tPtr >> 2) + tCount * 3));

      const stats = {
        ms: m._qorcut_out_last_ms(),
        verts: vCount,
        tris: tCount,
        boundaryEdges: m._qorcut_out_boundary_edges(),
        nonManifoldEdges: m._qorcut_out_nonmanifold_edges(),
        skippedPct: m._qorcut_out_skipped_pct(),
      };

      m._qorcut_reset();
      return { positions, indices, stats };
    } finally {
      m._qorcut_free(pVA);
      m._qorcut_free(pTA);
      m._qorcut_free(pVB);
      m._qorcut_free(pTB);
    }
  }

  /**
   * Convenience helper for Three.js BufferGeometry (supports indexed and non-indexed geometries).
   * @param {THREE.BufferGeometry} geoA
   * @param {THREE.BufferGeometry} geoB
   * @param {number} op - QORCUT_OP.UNION | DIFF | INTERSECT
   * @param {typeof import('three')} THREE
   */
  booleanThree(geoA, geoB, op, THREE) {
    const extract = (geo) => {
      const posAttr = geo.attributes.position;
      const verts = posAttr.array instanceof Float32Array
        ? posAttr.array
        : new Float32Array(posAttr.array);
      let tris;
      if (geo.index) {
        tris = geo.index.array instanceof Uint32Array
          ? geo.index.array
          : new Uint32Array(geo.index.array);
      } else {
        tris = new Uint32Array(posAttr.count);
        for (let i = 0; i < posAttr.count; ++i) tris[i] = i;
      }
      return { verts, tris };
    };

    const a = extract(geoA);
    const b = extract(geoB);
    const res = this.booleanRaw(a.verts, a.tris, b.verts, b.tris, op);

    const outGeo = new THREE.BufferGeometry();
    outGeo.setAttribute('position', new THREE.BufferAttribute(res.positions, 3));
    outGeo.setIndex(new THREE.BufferAttribute(res.indices, 1));
    outGeo.computeVertexNormals();
    return { geometry: outGeo, stats: res.stats };
  }
}