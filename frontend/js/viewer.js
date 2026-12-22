// 3D viewer. Renders on demand only, so it leaves the GPU to the models.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

export const MODES = [
  ['shaded', 'Shaded'], ['clay', 'Clay'], ['matcap', 'Matcap'], ['wireframe', 'Wireframe'], ['normals', 'Normals'],
];
const BACKGROUND = 0x393b3f;

function matcapTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 256;
  const g = c.getContext('2d');
  g.fillStyle = '#2a211d';
  g.fillRect(0, 0, 256, 256);
  const spot = (x, y, r, stops) => {
    const grad = g.createRadialGradient(x, y, 0, x, y, r);
    stops.forEach(([o, col]) => grad.addColorStop(o, col));
    g.fillStyle = grad;
    g.fillRect(0, 0, 256, 256);
  };
  spot(104, 92, 170, [[0, '#e7c4ad'], [0.45, '#a9775f'], [1, '#3a2a2400']]);
  spot(210, 190, 80, [[0, '#6c86a888'], [1, '#6c86a800']]);      // cool rim light
  spot(88, 66, 34, [[0, '#fff5eacc'], [1, '#fff5ea00']]);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export class Viewer {
  constructor(canvas) {
    this.canvas = canvas;
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'low-power' });
    r.setPixelRatio(Math.min(devicePixelRatio, 2));
    r.toneMapping = THREE.NeutralToneMapping;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(BACKGROUND);
    const pmrem = new THREE.PMREMGenerator(r);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();

    this.sun = new THREE.DirectionalLight(0xffffff, 1.6);
    this.scene.add(this.sun);
    this.grid = new THREE.GridHelper(8, 32, 0x6d727a, 0x4c4f55);
    this.grid.position.y = -1;
    this.scene.add(this.grid);

    this.camera = new THREE.PerspectiveCamera(35, 1, 0.01, 60);
    this.camera.position.set(2.6, 1.6, 4);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.autoRotateSpeed = 1.6;
    this.controls.addEventListener('change', () => this.draw());

    this.special = {
      clay: new THREE.MeshStandardMaterial({ color: 0xb4b6ba, roughness: 0.65 }),
      matcap: new THREE.MeshMatcapMaterial({ matcap: matcapTexture() }),
      normals: new THREE.MeshNormalMaterial(),
      // hidden lines: the body is painted in the background colour, edges go on top
      wireframe: new THREE.MeshBasicMaterial({ color: BACKGROUND, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1, toneMapped: false }),
    };
    this.lines = new THREE.MeshBasicMaterial({ color: 0xd5d8dc, wireframe: true, transparent: true, opacity: 0.55, toneMapped: false });
    this.mode = 'shaded';
    this.model = null;
    this.ticket = 0;
    this.setLight(40, 1);
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    this.resize();
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas.parentElement;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.draw();
  }

  draw() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      this.controls.update();           // fires "change" again while damping or spinning
      this.renderer.render(this.scene, this.camera);
      if (this.controls.autoRotate) this.draw();
    });
  }

  setLight(angle, power) {
    const a = THREE.MathUtils.degToRad(angle);
    this.sun.position.set(Math.sin(a) * 4, 4.5, Math.cos(a) * 4);
    this.sun.intensity = 1.3 * power;
    this.scene.environmentIntensity = 0.6 * power;
    this.scene.environmentRotation.y = a;
    this.draw();
  }

  setGrid(on) { this.grid.visible = on; this.draw(); }
  setSpin(on) { this.controls.autoRotate = on; this.draw(); }

  setMode(mode) {
    this.mode = mode;
    const material = this.special[mode];
    this.model?.traverse((o) => {
      if (!o.isMesh) return;
      if (o.userData.overlay) { o.visible = mode === 'wireframe'; return; }
      if (material) material.side = o.userData.original.side;      // open surfaces have no back
      o.material = material ?? o.userData.original;
    });
    this.draw();
  }

  fit() {
    this.controls.target.set(0, 0, 0);
    const dir = this.camera.position.clone().normalize();
    const narrow = Math.min(1, this.camera.aspect);
    this.camera.position.copy(dir.multiplyScalar(4 / narrow));
    this.controls.update();
    this.draw();
  }

  clear() {
    if (!this.model) return;
    this.scene.remove(this.model);
    this.model.traverse((o) => {
      if (!o.isMesh || o.userData.overlay) return;
      o.geometry.dispose();
      for (const v of Object.values(o.userData.original)) if (v?.isTexture) { v.source.data?.close?.(); v.dispose(); }
      o.userData.original.dispose();
    });
    this.model = null;
    this.draw();
  }

  // Returns false when a newer load replaced this one.
  async load(url) {
    const ticket = ++this.ticket;
    const { scene: model } = await new GLTFLoader().loadAsync(url);
    if (ticket !== this.ticket) return false;
    const first = !this.model;
    this.clear();
    const meshes = [];
    model.traverse((o) => { if (o.isMesh) meshes.push(o); });
    const aniso = this.renderer.capabilities.getMaxAnisotropy();
    const faces = meshes.reduce((n, m) => n + (m.geometry.index ?? m.geometry.attributes.position).count / 3, 0);
    this.lines.opacity = Math.min(0.55, Math.max(0.12, 11000 / faces));     // dense meshes stay readable
    for (const m of meshes) {
      m.userData.original = m.material;
      if (m.material.map) m.material.map.anisotropy = aniso;
      const overlay = new THREE.Mesh(m.geometry, this.lines);
      overlay.userData.overlay = true;
      m.add(overlay);
    }
    const box = new THREE.Box3().setFromObject(model);
    model.position.sub(box.getCenter(new THREE.Vector3()));
    this.grid.position.y = -(box.max.y - box.min.y) / 2;
    this.model = model;
    this.scene.add(model);
    this.setMode(this.mode);
    if (first) this.fit();
    return true;
  }
}
