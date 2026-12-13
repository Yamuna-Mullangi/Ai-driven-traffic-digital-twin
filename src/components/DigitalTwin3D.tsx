import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import {
  Camera,
  Car,
  ChevronDown,
  ChevronUp,
  CloudFog,
  CloudRain,
  CloudSun,
  Gauge,
  Pause,
  Play,
  RotateCcw,
  Siren,
  SlidersHorizontal,
  Square,
  Trash2,
} from 'lucide-react';
import {
  ApproachId,
  ControllerType,
  MARLJunctionId,
  SignalColor,
  SignalPhaseId,
  SimulationTickFrame,
  VehicleState,
  WeatherCondition,
} from '../shared/types.ts';

interface DigitalTwin3DProps {
  frame: SimulationTickFrame | null;
  compact?: boolean;
  showControls?: boolean;
  onWeatherChange?: (w: WeatherCondition) => void;
  onControllerChange?: (c: ControllerType) => void;
  onDemandChange?: (demand: number) => void;
  onDispatchEmergency?: (approach?: ApproachId) => void;
  onAddVehicle?: (approach?: ApproachId, vtype?: 'car' | 'bus') => void;
  onClearVehicles?: () => void;
  onStartSimulation?: () => void;
  onStopSimulation?: () => void;
  onResetSimulation?: () => void;
  onToggleRunning?: () => void;
}

type CameraPreset = 'grid' | 'top' | 'focus_j0' | 'corridor';

const CAMERA_PRESETS: Record<
  CameraPreset,
  { pos: [number, number, number]; target: [number, number, number]; label: string }
> = {
  grid: { pos: [272, 138, 224], target: [120, 2, 60], label: '6-Grid Overview' },
  top: { pos: [120, 275, 61], target: [120, 0, 60], label: 'Top-Down Grid' },
  focus_j0: { pos: [44, 34, 44], target: [0, 1, 0], label: 'Focus J0' },
  corridor: { pos: [-62, 32, 60], target: [120, 4, 60], label: 'Green Wave' },
};

const JUNCTION_POSITIONS: { id: MARLJunctionId; x: number; z: number }[] = [
  { id: 'J0', x: 0, z: 0 },
  { id: 'J1', x: 120, z: 0 },
  { id: 'J2', x: 240, z: 0 },
  { id: 'J3', x: 0, z: 120 },
  { id: 'J4', x: 120, z: 120 },
  { id: 'J5', x: 240, z: 120 },
];

const GNN_UNDIRECTED_LINKS: {
  key: string;
  linkIds: [string, string];
  from: MARLJunctionId;
  to: MARLJunctionId;
}[] = [
  { key: 'J0-J1', linkIds: ['J0_J1', 'J1_J0'], from: 'J0', to: 'J1' },
  { key: 'J1-J2', linkIds: ['J1_J2', 'J2_J1'], from: 'J1', to: 'J2' },
  { key: 'J3-J4', linkIds: ['J3_J4', 'J4_J3'], from: 'J3', to: 'J4' },
  { key: 'J4-J5', linkIds: ['J4_J5', 'J5_J4'], from: 'J4', to: 'J5' },
  { key: 'J0-J3', linkIds: ['J0_J3', 'J3_J0'], from: 'J0', to: 'J3' },
  { key: 'J1-J4', linkIds: ['J1_J4', 'J4_J1'], from: 'J1', to: 'J4' },
  { key: 'J2-J5', linkIds: ['J2_J5', 'J5_J2'], from: 'J2', to: 'J5' },
];

// Pre-allocated scratch helpers outside animation loop (zero GC in tick)
const _camGoalPos = new THREE.Vector3();
const _camGoalTarget = new THREE.Vector3();
const _packetPos = new THREE.Vector3();
const _dummy = new THREE.Object3D();

function detectSoftwareGl(): boolean {
  try {
    const gl = document.createElement('canvas').getContext('webgl2');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return true;
  }
}

function phaseToAxisColors(phase: SignalPhaseId): { ns: SignalColor; ew: SignalColor } {
  switch (phase) {
    case 'NS_GREEN':
      return { ns: 'green', ew: 'red' };
    case 'NS_YELLOW':
      return { ns: 'yellow', ew: 'red' };
    case 'EW_GREEN':
      return { ns: 'red', ew: 'green' };
    case 'EW_YELLOW':
      return { ns: 'red', ew: 'yellow' };
  }
}

function createRoadTexture(maxAnisotropy: number, repeatY: number): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext('2d')!;

  ctx.fillStyle = '#2b323c';
  ctx.fillRect(0, 0, 512, 512);

  for (let i = 0; i < 3200; i++) {
    const x = (i * 73) % 512;
    const y = (i * 197) % 512;
    ctx.fillStyle = i % 2 === 0 ? 'rgba(255,255,255,0.035)' : 'rgba(0,0,0,0.06)';
    ctx.fillRect(x, y, 2, 2);
  }

  ctx.fillStyle = '#cbd5e1';
  ctx.fillRect(14, 0, 6, 512);
  ctx.fillRect(492, 0, 6, 512);

  ctx.fillStyle = '#eab308';
  ctx.fillRect(249, 0, 5, 512);
  ctx.fillRect(258, 0, 5, 512);

  ctx.fillStyle = '#e2e8f0';
  for (let y = 12; y < 512; y += 56) {
    ctx.fillRect(130, y, 5, 28);
    ctx.fillRect(377, y, 5, 28);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(1, repeatY);
  tex.anisotropy = maxAnisotropy;
  return tex;
}

function createBuildingFacadeTexture(
  baseHex: string,
  accentHex: string,
  maxAnisotropy: number
): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext('2d')!;

  ctx.fillStyle = baseHex;
  ctx.fillRect(0, 0, 256, 256);

  ctx.fillStyle = accentHex;
  for (let y = 0; y < 256; y += 32) {
    ctx.fillRect(0, y, 256, 3);
  }

  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < 6; col++) {
      const wx = 12 + col * 40;
      const wy = 7 + row * 32;
      ctx.fillStyle = (row + col) % 5 === 0 ? '#64748b' : '#334155';
      ctx.fillRect(wx, wy, 26, 18);
      ctx.fillStyle = 'rgba(226,232,240,0.22)';
      ctx.fillRect(wx + 2, wy + 2, 10, 6);
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = maxAnisotropy;
  return tex;
}

function createJunctionLabelSprite(id: MARLJunctionId): {
  sprite: THREE.Sprite;
  texture: THREE.CanvasTexture;
} {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 96;
  const ctx = canvas.getContext('2d')!;

  ctx.fillStyle = '#0f172a';
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 6;
  ctx.beginPath();
  ctx.roundRect(12, 12, 232, 72, 16);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#f8fafc';
  ctx.font = 'bold 42px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(id, 128, 50);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const material = new THREE.SpriteMaterial({ map: texture, transparent: true, depthTest: false });
  const sprite = new THREE.Sprite(material);
  sprite.scale.set(16, 6, 1);
  sprite.renderOrder = 10;
  return { sprite, texture };
}

/**
 * Composite 9-11 part procedural vehicle meshes grounded at y = 0.
 */
function buildVehicleMesh(v: VehicleState): THREE.Group {
  const group = new THREE.Group();

  const tireMat = new THREE.MeshStandardMaterial({ color: 0x18181b, roughness: 0.9, metalness: 0.05 });
  const rimMat = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, roughness: 0.25, metalness: 0.85 });
  const glassMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.12, metalness: 0.65 });
  const headMat = new THREE.MeshStandardMaterial({
    color: 0xfef9c3,
    emissive: 0xfef08a,
    emissiveIntensity: 1.1,
    roughness: 0.2,
  });
  const brakeMat = new THREE.MeshStandardMaterial({
    color: 0x991b1b,
    emissive: 0xef4444,
    emissiveIntensity: 0.45,
    roughness: 0.25,
  });
  group.userData.brakeMat = brakeMat;

  const addWheel = (x: number, y: number, z: number, r: number) => {
    const wheel = new THREE.Mesh(new THREE.CylinderGeometry(r, r, 0.26, 10), tireMat);
    wheel.rotation.z = Math.PI / 2;
    wheel.position.set(x, y, z);
    group.add(wheel);
    const hub = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.52, r * 0.52, 0.28, 8), rimMat);
    hub.rotation.z = Math.PI / 2;
    hub.position.set(x, y, z);
    group.add(hub);
  };

  if (v.type === 'bus') {
    const bodyMat = new THREE.MeshStandardMaterial({
      color: 0xd97706,
      roughness: 0.35,
      metalness: 0.25,
    });
    const trimMat = new THREE.MeshStandardMaterial({
      color: 0xf8fafc,
      roughness: 0.5,
      metalness: 0.1,
    });
    const chassis = new THREE.Mesh(new THREE.BoxGeometry(2.35, 2.35, 9.0), bodyMat);
    chassis.position.set(0, 1.55, 0);
    chassis.castShadow = true;
    chassis.receiveShadow = true;
    group.add(chassis);

    const roof = new THREE.Mesh(new THREE.BoxGeometry(2.2, 0.18, 8.6), trimMat);
    roof.position.set(0, 2.8, 0);
    group.add(roof);

    const acPod = new THREE.Mesh(new THREE.BoxGeometry(1.4, 0.32, 2.6), trimMat);
    acPod.position.set(0, 3.0, -0.4);
    group.add(acPod);

    const windows = new THREE.Mesh(new THREE.BoxGeometry(2.39, 0.92, 8.2), glassMat);
    windows.position.set(0, 1.95, 0.15);
    group.add(windows);

    const hl = new THREE.Mesh(new THREE.BoxGeometry(1.9, 0.22, 0.08), headMat);
    hl.position.set(0, 0.85, 4.52);
    group.add(hl);

    const tl = new THREE.Mesh(new THREE.BoxGeometry(1.9, 0.24, 0.08), brakeMat);
    tl.position.set(0, 0.9, -4.52);
    group.add(tl);

    addWheel(-1.12, 0.48, 2.8, 0.48);
    addWheel(1.12, 0.48, 2.8, 0.48);
    addWheel(-1.12, 0.48, -2.8, 0.48);
    addWheel(1.12, 0.48, -2.8, 0.48);
  } else if (v.type === 'emergency') {
    const whiteMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.28, metalness: 0.15 });
    const redMat = new THREE.MeshStandardMaterial({ color: 0xdc2626, roughness: 0.35, metalness: 0.2 });

    const medBox = new THREE.Mesh(new THREE.BoxGeometry(2.18, 1.95, 3.9), whiteMat);
    medBox.position.set(0, 1.38, -0.95);
    medBox.castShadow = true;
    group.add(medBox);

    const stripe = new THREE.Mesh(new THREE.BoxGeometry(2.22, 0.34, 3.94), redMat);
    stripe.position.set(0, 1.15, -0.95);
    group.add(stripe);

    const cab = new THREE.Mesh(new THREE.BoxGeometry(2.02, 1.45, 2.1), whiteMat);
    cab.position.set(0, 1.12, 1.85);
    cab.castShadow = true;
    group.add(cab);

    const windshield = new THREE.Mesh(new THREE.BoxGeometry(1.88, 0.65, 0.95), glassMat);
    windshield.position.set(0, 1.42, 2.25);
    group.add(windshield);

    const redStrobeMat = new THREE.MeshStandardMaterial({
      color: 0xef4444,
      emissive: 0xef4444,
      emissiveIntensity: 2.2,
      roughness: 0.15,
    });
    const blueStrobeMat = new THREE.MeshStandardMaterial({
      color: 0x3b82f6,
      emissive: 0x2563eb,
      emissiveIntensity: 0.4,
      roughness: 0.15,
    });
    const barBase = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.12, 0.36), tireMat);
    barBase.position.set(0, 2.42, 0.75);
    group.add(barBase);

    const strobeL = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.2, 0.32), redStrobeMat);
    strobeL.position.set(-0.38, 2.52, 0.75);
    group.add(strobeL);

    const strobeR = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.2, 0.32), blueStrobeMat);
    strobeR.position.set(0.38, 2.52, 0.75);
    group.add(strobeR);

    group.userData.redStrobeMat = redStrobeMat;
    group.userData.blueStrobeMat = blueStrobeMat;

    const beaconRingMat = new THREE.MeshBasicMaterial({
      color: 0xef4444,
      transparent: true,
      opacity: 0.72,
      side: THREE.DoubleSide,
    });
    const beaconRing = new THREE.Mesh(new THREE.RingGeometry(2.4, 3.2, 24), beaconRingMat);
    beaconRing.rotation.x = -Math.PI / 2;
    beaconRing.position.set(0, 0.08, 0);
    group.add(beaconRing);
    group.userData.beaconRingMat = beaconRingMat;

    const hl = new THREE.Mesh(new THREE.BoxGeometry(1.65, 0.2, 0.08), headMat);
    hl.position.set(0, 0.72, 2.92);
    group.add(hl);

    const tl = new THREE.Mesh(new THREE.BoxGeometry(1.8, 0.24, 0.08), brakeMat);
    tl.position.set(0, 0.85, -2.92);
    group.add(tl);

    addWheel(-1.02, 0.42, 1.95, 0.42);
    addWheel(1.02, 0.42, 1.95, 0.42);
    addWheel(-1.02, 0.42, -1.75, 0.42);
    addWheel(1.02, 0.42, -1.75, 0.42);
  } else {
    const paintMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(v.colorHex || '#2563eb'),
      roughness: 0.26,
      metalness: 0.52,
    });
    group.userData.paintMat = paintMat;
    const chassis = new THREE.Mesh(new THREE.BoxGeometry(1.86, 0.68, 4.25), paintMat);
    chassis.position.set(0, 0.62, 0);
    chassis.castShadow = true;
    chassis.receiveShadow = true;
    group.add(chassis);

    const cabin = new THREE.Mesh(new THREE.BoxGeometry(1.62, 0.56, 2.25), paintMat);
    cabin.position.set(0, 1.18, -0.15);
    cabin.castShadow = true;
    group.add(cabin);

    const glass = new THREE.Mesh(new THREE.BoxGeometry(1.66, 0.46, 2.02), glassMat);
    glass.position.set(0, 1.19, -0.15);
    group.add(glass);

    const hl = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.14, 0.08), headMat);
    hl.position.set(0, 0.66, 2.14);
    group.add(hl);

    const tl = new THREE.Mesh(new THREE.BoxGeometry(1.52, 0.14, 0.08), brakeMat);
    tl.position.set(0, 0.68, -2.14);
    group.add(tl);

    addWheel(-0.92, 0.34, 1.32, 0.34);
    addWheel(0.92, 0.34, 1.32, 0.34);
    addWheel(-0.92, 0.34, -1.32, 0.34);
    addWheel(0.92, 0.34, -1.32, 0.34);
  }

  return group;
}

interface TrafficLightAssembly {
  junctionId: MARLJunctionId;
  axis: 'NS' | 'EW';
  redMat: THREE.MeshStandardMaterial;
  yellowMat: THREE.MeshStandardMaterial;
  greenMat: THREE.MeshStandardMaterial;
}

function buildSignalGantry(
  junctionId: MARLJunctionId,
  x: number,
  z: number,
  rotY: number,
  axis: 'NS' | 'EW',
  steelMat: THREE.MeshStandardMaterial,
  housingMat: THREE.MeshStandardMaterial
): { group: THREE.Group; assembly: TrafficLightAssembly } {
  const group = new THREE.Group();
  group.position.set(x, 0, z);
  group.rotation.y = rotY;

  const base = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.55, 0.45, 8), steelMat);
  base.position.set(0, 0.225, 0);
  group.add(base);

  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.24, 6.4, 10), steelMat);
  pole.position.set(0, 3.2, 0);
  group.add(pole);

  const arm = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.16, 6.8, 8), steelMat);
  arm.rotation.z = Math.PI / 2;
  arm.position.set(3.3, 6.1, 0);
  group.add(arm);

  const head = new THREE.Mesh(new THREE.BoxGeometry(0.75, 1.9, 0.6), housingMat);
  head.position.set(4.3, 5.55, 0);
  group.add(head);

  const redMat = new THREE.MeshStandardMaterial({
    color: 0x450a0a,
    emissive: 0xef4444,
    emissiveIntensity: 0.08,
    roughness: 0.2,
  });
  const yellowMat = new THREE.MeshStandardMaterial({
    color: 0x451a03,
    emissive: 0xf59e0b,
    emissiveIntensity: 0.08,
    roughness: 0.2,
  });
  const greenMat = new THREE.MeshStandardMaterial({
    color: 0x052e16,
    emissive: 0x10b981,
    emissiveIntensity: 0.08,
    roughness: 0.2,
  });

  const lensGeo = new THREE.CylinderGeometry(0.22, 0.22, 0.14, 12);
  const addLens = (mat: THREE.MeshStandardMaterial, yOffset: number) => {
    const front = new THREE.Mesh(lensGeo, mat);
    front.rotation.x = Math.PI / 2;
    front.position.set(4.3, 5.55 + yOffset, 0.31);
    group.add(front);
    const back = new THREE.Mesh(lensGeo, mat);
    back.rotation.x = Math.PI / 2;
    back.position.set(4.3, 5.55 + yOffset, -0.31);
    group.add(back);
  };

  addLens(redMat, 0.54);
  addLens(yellowMat, 0);
  addLens(greenMat, -0.54);

  return { group, assembly: { junctionId, axis, redMat, yellowMat, greenMat } };
}

export const DigitalTwin3D: React.FC<DigitalTwin3DProps> = ({
  frame,
  compact = false,
  showControls = false,
  onWeatherChange,
  onControllerChange,
  onDemandChange,
  onDispatchEmergency,
  onAddVehicle,
  onClearVehicles,
  onStartSimulation,
  onStopSimulation,
  onResetSimulation,
  onToggleRunning,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const frameRef = useRef<SimulationTickFrame | null>(frame);
  const presetRef = useRef<{ active: boolean; preset: CameraPreset }>({
    active: false,
    preset: 'grid',
  });
  const [activePreset, setActivePreset] = useState<CameraPreset>('grid');
  const [dockCollapsed, setDockCollapsed] = useState(false);
  const autoFocusedJ0Ref = useRef(false);

  useEffect(() => {
    frameRef.current = frame;
    if (frame && !frame.marlNetwork && !autoFocusedJ0Ref.current) {
      autoFocusedJ0Ref.current = true;
      setActivePreset('focus_j0');
      presetRef.current = { active: true, preset: 'focus_j0' };
    }
  }, [frame]);

  const selectPreset = (preset: CameraPreset) => {
    setActivePreset(preset);
    presetRef.current = { active: true, preset };
  };

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const isSoftwareGl = detectSoftwareGl();
    const width = container.clientWidth || 800;
    const height = container.clientHeight || 520;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xdce6f2);
    scene.fog = new THREE.FogExp2(0xdce6f2, 0.0018);

    const camera = new THREE.PerspectiveCamera(44, width / height, 1.0, 950);
    camera.position.set(272, 138, 224);

    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: 'high-performance',
    });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.appendChild(renderer.domElement);

    // Studio procedural environment map for realistic PBR metal/glass reflections
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTex;
    pmrem.dispose();

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(120, 2, 60);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.07;
    controls.maxPolarAngle = Math.PI / 2 - 0.05;
    controls.minDistance = 24;
    controls.maxDistance = 420;
    controls.addEventListener('start', () => {
      presetRef.current.active = false;
    });

    // Warm Sun Key + Cool Sky Hemisphere Fill + Rim Light
    const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x64748b, 0.78);
    scene.add(hemiLight);

    const sunLight = new THREE.DirectionalLight(0xfff5e0, 1.45);
    sunLight.position.set(220, 170, 160);
    sunLight.castShadow = !isSoftwareGl;
    sunLight.shadow.mapSize.set(1024, 1024);
    sunLight.shadow.camera.left = -220;
    sunLight.shadow.camera.right = 220;
    sunLight.shadow.camera.top = 180;
    sunLight.shadow.camera.bottom = -180;
    sunLight.shadow.camera.near = 20;
    sunLight.shadow.camera.far = 520;
    sunLight.shadow.bias = -0.0005;
    sunLight.shadow.normalBias = 0.02;
    scene.add(sunLight);

    const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.35);
    rimLight.position.set(-120, 60, -100);
    scene.add(rimLight);

    const maxAniso = renderer.capabilities.getMaxAnisotropy();
    const disposables: { dispose: () => void }[] = [envTex];

    // Extended urban terrain ground plane centered at grid midpoint (120, 60)
    const terrainMat = new THREE.MeshStandardMaterial({
      color: 0xcbd5e1,
      roughness: 0.92,
      metalness: 0.02,
    });
    const terrain = new THREE.Mesh(new THREE.PlaneGeometry(1100, 900), terrainMat);
    terrain.rotation.x = -Math.PI / 2;
    terrain.position.set(120, -0.06, 60);
    terrain.receiveShadow = true;
    scene.add(terrain);

    // Multi-Intersection 2×3 Arterial Road Network:
    // 3 NS Avenues at x = 0, 120, 240 (length 340m spanning z = -110..230)
    // 2 EW Avenues at z = 0, 120 (length 460m spanning x = -110..350)
    const roadTexNS = createRoadTexture(maxAniso, 22);
    const roadTexEW = createRoadTexture(maxAniso, 28);
    disposables.push(roadTexNS, roadTexEW);

    const roadMatNS = new THREE.MeshStandardMaterial({
      map: roadTexNS,
      roughness: 0.82,
      metalness: 0.06,
    });
    const roadMatEW = new THREE.MeshStandardMaterial({
      map: roadTexEW,
      roughness: 0.82,
      metalness: 0.06,
    });
    const centerBoxMat = new THREE.MeshStandardMaterial({
      color: 0x2b323c,
      roughness: 0.82,
      metalness: 0.06,
    });

    for (const rx of [0, 120, 240]) {
      const roadNS = new THREE.Mesh(new THREE.PlaneGeometry(15.2, 340), roadMatNS);
      roadNS.rotation.x = -Math.PI / 2;
      roadNS.position.set(rx, 0.01, 60);
      roadNS.receiveShadow = true;
      scene.add(roadNS);
    }

    for (const rz of [0, 120]) {
      const roadEW = new THREE.Mesh(new THREE.PlaneGeometry(15.2, 460), roadMatEW);
      roadEW.rotation.x = -Math.PI / 2;
      roadEW.rotation.z = Math.PI / 2;
      roadEW.position.set(120, 0.015, rz);
      roadEW.receiveShadow = true;
      scene.add(roadEW);
    }

    // Shared materials for crosswalks, gantries, buildings, and trees
    const paintWhiteMat = new THREE.MeshStandardMaterial({
      color: 0xf1f5f9,
      roughness: 0.7,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });
    const steelMat = new THREE.MeshStandardMaterial({
      color: 0x475569,
      roughness: 0.35,
      metalness: 0.78,
    });
    const housingMat = new THREE.MeshStandardMaterial({
      color: 0x0f172a,
      roughness: 0.6,
      metalness: 0.2,
    });

    // Build all 6 Signalized Intersections (asphalt box, crosswalks, 4 signal gantries, floating J0–J5 beacon)
    const signalAssemblies: TrafficLightAssembly[] = [];
    const junctionBeacons = new Map<MARLJunctionId, THREE.Mesh>();

    const addCrosswalkAt = (cx: number, cz: number, axis: 'NS' | 'EW', offset: number) => {
      for (let i = -3; i <= 3; i++) {
        const stripe = new THREE.Mesh(
          new THREE.PlaneGeometry(axis === 'NS' ? 1.1 : 3.0, axis === 'NS' ? 3.0 : 1.1),
          paintWhiteMat
        );
        stripe.rotation.x = -Math.PI / 2;
        stripe.position.set(
          cx + (axis === 'NS' ? i * 1.95 : offset),
          0.04,
          cz + (axis === 'NS' ? offset : i * 1.95)
        );
        scene.add(stripe);
      }
      const stopSignOffset = offset > 0 ? offset + 2.8 : offset - 2.8;
      const stopBar = new THREE.Mesh(
        new THREE.PlaneGeometry(axis === 'NS' ? 6.8 : 0.55, axis === 'NS' ? 0.55 : 6.8),
        paintWhiteMat
      );
      stopBar.rotation.x = -Math.PI / 2;
      stopBar.position.set(
        cx + (axis === 'NS' ? (offset < 0 ? -3.7 : 3.7) : stopSignOffset),
        0.04,
        cz + (axis === 'NS' ? stopSignOffset : offset < 0 ? 3.7 : -3.7)
      );
      scene.add(stopBar);
    };

    const beaconGeo = new THREE.OctahedronGeometry(2.3, 0);

    for (const jSpec of JUNCTION_POSITIONS) {
      // Asphalt intersection deck
      const centerBox = new THREE.Mesh(new THREE.PlaneGeometry(16.4, 16.4), centerBoxMat);
      centerBox.rotation.x = -Math.PI / 2;
      centerBox.position.set(jSpec.x, 0.025, jSpec.z);
      centerBox.receiveShadow = true;
      scene.add(centerBox);

      // 4 crosswalks + stop bars
      addCrosswalkAt(jSpec.x, jSpec.z, 'NS', -10.8);
      addCrosswalkAt(jSpec.x, jSpec.z, 'NS', 10.8);
      addCrosswalkAt(jSpec.x, jSpec.z, 'EW', -10.8);
      addCrosswalkAt(jSpec.x, jSpec.z, 'EW', 10.8);

      // 4 cantilevered overhead signal gantries
      const gantryOffsets: { dx: number; dz: number; rotY: number; axis: 'NS' | 'EW' }[] = [
        { dx: -9.4, dz: -13.2, rotY: 0, axis: 'NS' },
        { dx: 9.4, dz: 13.2, rotY: Math.PI, axis: 'NS' },
        { dx: 13.2, dz: -9.4, rotY: -Math.PI / 2, axis: 'EW' },
        { dx: -13.2, dz: 9.4, rotY: Math.PI / 2, axis: 'EW' },
      ];
      for (const g of gantryOffsets) {
        const built = buildSignalGantry(
          jSpec.id,
          jSpec.x + g.dx,
          jSpec.z + g.dz,
          g.rotY,
          g.axis,
          steelMat,
          housingMat
        );
        scene.add(built.group);
        signalAssemblies.push(built.assembly);
      }

      // Floating GNN Node Crystal & Label Sprite above each intersection
      const beaconMat = new THREE.MeshStandardMaterial({
        color: 0x0ea5e9,
        emissive: 0x0ea5e9,
        emissiveIntensity: 0.9,
        roughness: 0.2,
        metalness: 0.4,
      });
      const beacon = new THREE.Mesh(beaconGeo, beaconMat);
      beacon.position.set(jSpec.x, 14.5, jSpec.z);
      scene.add(beacon);
      junctionBeacons.set(jSpec.id, beacon);

      const { sprite, texture } = createJunctionLabelSprite(jSpec.id);
      sprite.position.set(jSpec.x, 20.5, jSpec.z);
      scene.add(sprite);
      disposables.push(texture);
    }

    // 7 Elevated 3D GNN Message-Passing Arches + 14 Bidirectional Animated Message Packets
    const jPosMap = new Map(JUNCTION_POSITIONS.map((j) => [j.id, j]));
    interface GnnArchVisual {
      linkIds: [string, string];
      curve: THREE.QuadraticBezierCurve3;
      tubeMat: THREE.MeshStandardMaterial;
      packetFwd: THREE.Mesh;
      packetRev: THREE.Mesh;
      packetMat: THREE.MeshStandardMaterial;
      phaseOffset: number;
    }
    const gnnArches: GnnArchVisual[] = [];
    const packetGeo = new THREE.SphereGeometry(1.45, 12, 12);

    GNN_UNDIRECTED_LINKS.forEach((spec, idx) => {
      const pA = jPosMap.get(spec.from)!;
      const pB = jPosMap.get(spec.to)!;
      const start = new THREE.Vector3(pA.x, 14.5, pA.z);
      const end = new THREE.Vector3(pB.x, 14.5, pB.z);
      const mid = new THREE.Vector3((pA.x + pB.x) / 2, 27.5, (pA.z + pB.z) / 2);
      const curve = new THREE.QuadraticBezierCurve3(start, mid, end);

      const tubeGeo = new THREE.TubeGeometry(curve, 24, 0.48, 8, false);
      const tubeMat = new THREE.MeshStandardMaterial({
        color: 0x10b981,
        emissive: 0x10b981,
        emissiveIntensity: 0.75,
        roughness: 0.25,
        transparent: true,
        opacity: 0.78,
      });
      const tube = new THREE.Mesh(tubeGeo, tubeMat);
      scene.add(tube);

      const packetMat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        emissive: 0x38bdf8,
        emissiveIntensity: 1.9,
        roughness: 0.15,
      });
      const packetFwd = new THREE.Mesh(packetGeo, packetMat);
      const packetRev = new THREE.Mesh(packetGeo, packetMat);
      scene.add(packetFwd, packetRev);

      gnnArches.push({
        linkIds: spec.linkIds,
        curve,
        tubeMat,
        packetFwd,
        packetRev,
        packetMat,
        phaseOffset: idx * 0.17,
      });
    });

    // Urban City Blocks, Glazed Civic Buildings & Trees nested cleanly between the 2×3 road corridors
    const sidewalkMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.88 });
    const lawnMat = new THREE.MeshStandardMaterial({ color: 0x86a68c, roughness: 0.92 });
    const facadeA = createBuildingFacadeTexture('#e2e8f0', '#94a3b8', maxAniso);
    const facadeB = createBuildingFacadeTexture('#cbd5e1', '#64748b', maxAniso);
    disposables.push(facadeA, facadeB);
    const roofMat = new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.85 });
    const bMatA = new THREE.MeshStandardMaterial({ map: facadeA, roughness: 0.65, metalness: 0.12 });
    const bMatB = new THREE.MeshStandardMaterial({ map: facadeB, roughness: 0.65, metalness: 0.12 });

    const trunkGeo = new THREE.CylinderGeometry(0.22, 0.32, 2.2, 7);
    const trunkMat = new THREE.MeshStandardMaterial({ color: 0x5c4033, roughness: 0.92 });
    const canopyGeo = new THREE.DodecahedronGeometry(1.75, 0);
    const canopyMat = new THREE.MeshStandardMaterial({ color: 0x3f6f4f, roughness: 0.85 });

    // 12 city blocks centered at x ∈ {-60, 60, 180, 300}, z ∈ {-60, 60, 180} (each block = 98m × 98m clear of 15.2m roads!)
    const blockXs = [-60, 60, 180, 300];
    const blockZs = [-60, 60, 180];
    let blockIdx = 0;

    for (const bx of blockXs) {
      for (const bz of blockZs) {
        blockIdx++;
        const isInterior = bx > 0 && bx < 240 && bz > 0 && bz < 120;
        const pad = new THREE.Mesh(new THREE.BoxGeometry(96, 0.24, 96), sidewalkMat);
        pad.position.set(bx, 0.08, bz);
        pad.receiveShadow = true;
        scene.add(pad);

        const lawn = new THREE.Mesh(new THREE.BoxGeometry(82, 0.06, 82), lawnMat);
        lawn.position.set(bx, 0.22, bz);
        lawn.receiveShadow = true;
        scene.add(lawn);

        // Two composite buildings per urban block (kept moderate height on interior blocks so GNN arches stay unobstructed!)
        const h1 = isInterior ? 11 + (blockIdx % 3) * 2.8 : 15 + (blockIdx % 4) * 4.5;
        const w1 = 22 + (blockIdx % 2) * 5;
        const d1 = 20 + ((blockIdx + 1) % 2) * 5;
        const b1 = new THREE.Mesh(
          new THREE.BoxGeometry(w1, h1, d1),
          blockIdx % 2 === 0 ? bMatA : bMatB
        );
        b1.position.set(bx - 14, 0.25 + h1 / 2, bz - 12);
        b1.castShadow = !isSoftwareGl;
        b1.receiveShadow = true;
        scene.add(b1);

        const cap1 = new THREE.Mesh(new THREE.BoxGeometry(w1 * 0.6, 1.6, d1 * 0.58), roofMat);
        cap1.position.set(bx - 14, 0.25 + h1 + 0.8, bz - 12);
        scene.add(cap1);

        const h2 = isInterior ? 9 + ((blockIdx + 1) % 3) * 2.5 : 12 + ((blockIdx + 2) % 3) * 4.0;
        const b2 = new THREE.Mesh(
          new THREE.BoxGeometry(20, h2, 22),
          blockIdx % 2 === 0 ? bMatB : bMatA
        );
        b2.position.set(bx + 17, 0.25 + h2 / 2, bz + 15);
        b2.receiveShadow = true;
        scene.add(b2);

        // Corner street trees
        const corners: [number, number][] = [
          [bx - 39, bz - 39],
          [bx + 39, bz - 39],
          [bx - 39, bz + 39],
          [bx + 39, bz + 39],
        ];
        for (const [tx, tz] of corners) {
          const tree = new THREE.Group();
          tree.position.set(tx, 0.2, tz);
          const trunk = new THREE.Mesh(trunkGeo, trunkMat);
          trunk.position.y = 1.1;
          tree.add(trunk);
          const crown = new THREE.Mesh(canopyGeo, canopyMat);
          crown.position.y = 3.1;
          tree.add(crown);
          scene.add(tree);
        }
      }
    }

    // J0 Approach Queue Heatbars
    const heatbars: Record<ApproachId, { mesh: THREE.Mesh; mat: THREE.MeshStandardMaterial }> =
      {} as Record<ApproachId, { mesh: THREE.Mesh; mat: THREE.MeshStandardMaterial }>;
    const barGeo = new THREE.BoxGeometry(0.65, 0.14, 1);
    const barConfigs: { app: ApproachId; x: number; z: number; rotY: number }[] = [
      { app: 'N', x: -8.3, z: -16, rotY: 0 },
      { app: 'S', x: 8.3, z: 16, rotY: Math.PI },
      { app: 'E', x: 16, z: -8.3, rotY: -Math.PI / 2 },
      { app: 'W', x: -16, z: 8.3, rotY: Math.PI / 2 },
    ];
    for (const b of barConfigs) {
      const mat = new THREE.MeshStandardMaterial({
        color: 0x10b981,
        emissive: 0x10b981,
        emissiveIntensity: 0.45,
        roughness: 0.4,
      });
      const mesh = new THREE.Mesh(barGeo, mat);
      mesh.position.set(b.x, 0.28, b.z);
      mesh.rotation.y = b.rotY;
      scene.add(mesh);
      heatbars[b.app] = { mesh, mat };
    }

    // Rain particle InstancedMesh spanning the 6-intersection grid
    const RAIN_COUNT = 340;
    const rainGeo = new THREE.BoxGeometry(0.08, 2.6, 0.08);
    const rainMat = new THREE.MeshBasicMaterial({
      color: 0xcbd5e1,
      transparent: true,
      opacity: 0.55,
    });
    const rainMesh = new THREE.InstancedMesh(rainGeo, rainMat, RAIN_COUNT);
    rainMesh.frustumCulled = false;
    rainMesh.visible = false;
    const rainDrops = Array.from({ length: RAIN_COUNT }, (_, i) => ({
      x: ((i * 53) % 340) - 50,
      y: ((i * 19) % 58) + 2,
      z: ((i * 71) % 240) - 60,
      speed: 28 + (i % 7) * 2.5,
    }));
    scene.add(rainMesh);

    // Dynamic vehicle mesh registry synchronized 1:1 with ALL network vehicles (J0 + J1–J5)
    const vehicleMeshes = new Map<string, { group: THREE.Group; type: VehicleState['type'] }>();

    const updateTrafficLightColor = (asm: TrafficLightAssembly, color: SignalColor) => {
      asm.redMat.emissiveIntensity = color === 'red' ? 2.6 : 0.05;
      asm.yellowMat.emissiveIntensity = color === 'yellow' ? 2.6 : 0.05;
      asm.greenMat.emissiveIntensity = color === 'green' ? 2.6 : 0.05;
    };

    const clock = new THREE.Clock();
    let frameId = 0;
    let disposed = false;

    function afterDraw(cb: () => void) {
      if (disposed) return;
      const gl = renderer.getContext() as WebGL2RenderingContext;
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (disposed) {
          if (sync) gl.deleteSync(sync);
          return;
        }
        const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (state === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 80);
        }
      };
      frameId = window.setTimeout(poll, 5);
    }

    if (!isSoftwareGl) {
      renderer.compile(scene, camera);
    }

    function tick() {
      if (disposed) return;
      const dt = Math.min(0.1, clock.getDelta());
      const elapsed = clock.getElapsedTime();
      const currentFrame = frameRef.current;

      // Smooth damped camera preset transitions
      if (presetRef.current.active) {
        const spec = CAMERA_PRESETS[presetRef.current.preset];
        _camGoalPos.set(spec.pos[0], spec.pos[1], spec.pos[2]);
        _camGoalTarget.set(spec.target[0], spec.target[1], spec.target[2]);
        const alpha = 1 - Math.exp(-5.5 * dt);
        camera.position.lerp(_camGoalPos, alpha);
        controls.target.lerp(_camGoalTarget, alpha);
        if (
          camera.position.distanceTo(_camGoalPos) < 0.35 &&
          controls.target.distanceTo(_camGoalTarget) < 0.35
        ) {
          presetRef.current.active = false;
        }
      }

      if (currentFrame) {
        const marl = currentFrame.marlNetwork;
        const junctionMap = new Map(marl?.junctions.map((j) => [j.id, j]) ?? []);
        const linkMap = new Map(marl?.links.map((l) => [l.id, l]) ?? []);

        // 1. Synchronize all 24 Traffic Light Gantries across J0–J5 + floating GNN node beacons
        for (const asm of signalAssemblies) {
          const jState = junctionMap.get(asm.junctionId);
          const colors = jState
            ? phaseToAxisColors(jState.phase)
            : { ns: currentFrame.signal.nsColor, ew: currentFrame.signal.ewColor };
          updateTrafficLightColor(asm, asm.axis === 'NS' ? colors.ns : colors.ew);
        }

        for (const [jId, beacon] of junctionBeacons.entries()) {
          const jState = junctionMap.get(jId);
          beacon.rotation.y = elapsed * 0.9;
          const bMat = beacon.material as THREE.MeshStandardMaterial;
          if (jState) {
            const hex = jState.emergencyWaveActive
              ? 0xef4444
              : jState.phase === 'NS_GREEN'
                ? 0x10b981
                : jState.phase === 'EW_GREEN'
                  ? 0x3b82f6
                  : 0xf59e0b;
            bMat.color.setHex(hex);
            bMat.emissive.setHex(hex);
          }
        }

        // 2. Animate 3D GNN Message-Passing Arches & Packets between connected intersections
        const isGnnActive = currentFrame.config.controller === 'gnn_ppo';
        const packetSpeed = currentFrame.config.running ? (isGnnActive ? 0.38 : 0.16) : 0;

        for (const arch of gnnArches) {
          const l1 = linkMap.get(arch.linkIds[0]);
          const l2 = linkMap.get(arch.linkIds[1]);
          const maxSpill = Math.max(l1?.spillbackRatio ?? 0, l2?.spillbackRatio ?? 0);
          const synced = Boolean(l1?.greenWaveSynced || l2?.greenWaveSynced);

          const archHex =
            maxSpill >= 0.62 ? 0xdc2626 : synced ? 0x10b981 : maxSpill >= 0.35 ? 0xf59e0b : 0x0ea5e9;
          arch.tubeMat.color.setHex(archHex);
          arch.tubeMat.emissive.setHex(archHex);
          arch.tubeMat.opacity = isGnnActive ? 0.86 : 0.42;
          arch.tubeMat.emissiveIntensity = isGnnActive ? 0.95 : 0.35;

          const tFwd = (elapsed * packetSpeed + arch.phaseOffset) % 1;
          const tRev = 1 - ((elapsed * packetSpeed + arch.phaseOffset + 0.5) % 1);
          arch.curve.getPoint(tFwd, _packetPos);
          arch.packetFwd.position.copy(_packetPos);
          arch.curve.getPoint(tRev, _packetPos);
          arch.packetRev.position.copy(_packetPos);
          arch.packetFwd.visible = isGnnActive;
          arch.packetRev.visible = isGnnActive;
          arch.packetMat.emissive.setHex(synced ? 0x34d399 : 0x38bdf8);
        }

        // 3. Synchronize Weather Atmosphere
        const w = currentFrame.config.weather;
        if (w === 'rain') {
          (scene.background as THREE.Color).setHex(0x94a3b8);
          (scene.fog as THREE.FogExp2).color.setHex(0x94a3b8);
          (scene.fog as THREE.FogExp2).density = 0.0036;
          sunLight.intensity = 0.85;
          roadMatNS.roughness = 0.34;
          roadMatEW.roughness = 0.34;
          centerBoxMat.roughness = 0.34;
          rainMesh.visible = true;
          for (let i = 0; i < RAIN_COUNT; i++) {
            const drop = rainDrops[i];
            drop.y -= drop.speed * dt;
            if (drop.y < 0.5) drop.y = 58;
            _dummy.position.set(drop.x, drop.y, drop.z);
            _dummy.rotation.set(0, 0, 0.12);
            _dummy.scale.set(1, 1, 1);
            _dummy.updateMatrix();
            rainMesh.setMatrixAt(i, _dummy.matrix);
          }
          rainMesh.instanceMatrix.needsUpdate = true;
        } else if (w === 'fog') {
          (scene.background as THREE.Color).setHex(0xcbd5e1);
          (scene.fog as THREE.FogExp2).color.setHex(0xcbd5e1);
          (scene.fog as THREE.FogExp2).density = 0.0072;
          sunLight.intensity = 0.72;
          roadMatNS.roughness = 0.72;
          roadMatEW.roughness = 0.72;
          centerBoxMat.roughness = 0.72;
          rainMesh.visible = false;
        } else {
          (scene.background as THREE.Color).setHex(0xdce6f2);
          (scene.fog as THREE.FogExp2).color.setHex(0xdce6f2);
          (scene.fog as THREE.FogExp2).density = 0.0017;
          sunLight.intensity = 1.45;
          roadMatNS.roughness = 0.82;
          roadMatEW.roughness = 0.82;
          centerBoxMat.roughness = 0.82;
          rainMesh.visible = false;
        }

        // 4. Synchronize J0 Approach Queue Heatbars
        const apps: ApproachId[] = ['N', 'S', 'E', 'W'];
        for (const app of apps) {
          const q = currentFrame.approaches[app].queueLength;
          const bar = heatbars[app];
          const len = Math.max(1.5, Math.min(48, q * 5.2));
          bar.mesh.scale.z = THREE.MathUtils.damp(bar.mesh.scale.z, len, 6, dt);
          const baseDist = 15.5 + bar.mesh.scale.z * 0.5;
          if (app === 'N') bar.mesh.position.z = -baseDist;
          else if (app === 'S') bar.mesh.position.z = baseDist;
          else if (app === 'E') bar.mesh.position.x = baseDist;
          else bar.mesh.position.x = -baseDist;
          const hex = q >= 6 ? 0xdc2626 : q >= 3 ? 0xd97706 : 0x10b981;
          bar.mat.color.setHex(hex);
          bar.mat.emissive.setHex(hex);
        }

        // 5. Synchronize ALL Vehicles across J0 AND Connected Intersections J1–J5
        const allVehicles: VehicleState[] = [
          ...currentFrame.vehicles,
          ...(marl?.corridorVehicles ?? []),
        ];
        const activeIds = new Set<string>();
        for (const v of allVehicles) {
          activeIds.add(v.id);
          let entry = vehicleMeshes.get(v.id);
          if (!entry) {
            const grp = buildVehicleMesh(v);
            grp.position.set(v.x, 0, v.z);
            grp.rotation.y = v.heading;
            scene.add(grp);
            entry = { group: grp, type: v.type };
            vehicleMeshes.set(v.id, entry);
          } else {
            const jumpDist = Math.hypot(entry.group.position.x - v.x, entry.group.position.z - v.z);
            if (jumpDist > 22) {
              // Snap immediately on inter-junction handoff
              entry.group.position.set(v.x, 0, v.z);
            } else {
              entry.group.position.x = THREE.MathUtils.damp(entry.group.position.x, v.x, 12, dt);
              entry.group.position.z = THREE.MathUtils.damp(entry.group.position.z, v.z, 12, dt);
            }
            entry.group.rotation.y = v.heading;
          }

          const paintMat = entry.group.userData.paintMat as THREE.MeshStandardMaterial | undefined;
          if (paintMat && v.type === 'car') {
            if (v.waitingTime > 1.5 || v.speed < 0.8) {
              paintMat.color.setHex(0xdc2626); // Red: stopped/queued
            } else if (v.speed < 5.5) {
              paintMat.color.setHex(0xd97706); // Amber: slowing/congested
            } else {
              paintMat.color.setHex(0x2563eb); // Blue: free-flowing
            }
          }

          const brakeMat = entry.group.userData.brakeMat as THREE.MeshStandardMaterial | undefined;
          if (brakeMat) {
            brakeMat.emissiveIntensity = v.acceleration < -0.4 || v.speed < 0.8 ? 2.1 : 0.35;
          }

          if (v.type === 'emergency') {
            const flash = Math.floor(elapsed * 8) % 2 === 0;
            const redS = entry.group.userData.redStrobeMat as THREE.MeshStandardMaterial | undefined;
            const blueS = entry.group.userData.blueStrobeMat as THREE.MeshStandardMaterial | undefined;
            const ringMat = entry.group.userData.beaconRingMat as THREE.MeshBasicMaterial | undefined;
            if (redS && blueS) {
              redS.emissiveIntensity = flash ? 3.2 : 0.25;
              blueS.emissiveIntensity = flash ? 0.25 : 3.2;
            }
            if (ringMat) {
              ringMat.opacity = 0.4 + 0.45 * Math.abs(Math.sin(elapsed * 6.0));
            }
          }
        }

        for (const [id, entry] of vehicleMeshes.entries()) {
          if (!activeIds.has(id)) {
            scene.remove(entry.group);
            vehicleMeshes.delete(id);
          }
        }
      }

      controls.update();
      renderer.render(scene, camera);

      if (isSoftwareGl) afterDraw(tick);
      else frameId = requestAnimationFrame(tick);
    }

    tick();

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth || 800;
      const h = container.clientHeight || 520;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    const ro = new ResizeObserver(handleResize);
    ro.observe(container);

    return () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      ro.disconnect();
      controls.dispose();
      for (const d of disposables) d.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  const marl = frame?.marlNetwork;
  const fullDockVisible = showControls || !compact;
  const currentWeather = frame?.config.weather ?? 'clear';
  const currentDemand = frame?.config.demandMultiplier ?? 1.0;

  return (
    <div className="flex w-full flex-col rounded-lg border border-slate-200 bg-slate-900 shadow-xs overflow-hidden">
      {/* 3D WebGL Viewport Container */}
      <div
        className={`relative w-full overflow-hidden bg-slate-200 ${
          compact ? 'h-[380px]' : 'h-[calc(100vh-355px)] min-h-[360px]'
        }`}
      >
        {/* Dedicated isolated WebGL mount node */}
        <div ref={mountRef} className="w-full h-full cursor-grab active:cursor-grabbing" />

        {/* Minimal Top-Left Digital Twin Spec Overlay (No backdrop-blur over WebGL) */}
        <div className="pointer-events-none absolute top-3 left-3 z-10 max-w-[calc(100%-24px)] rounded-md border border-slate-700 bg-slate-900/92 px-3.5 py-2 text-slate-100">
          <div className="flex flex-wrap items-center gap-2 text-xs font-mono tabular-nums">
            {marl ? (
              <>
                <span className="font-semibold text-amber-300">DEMO 6-Grid (J0–J5)</span>
                <span className="text-slate-500">·</span>
                <span className="text-emerald-400">Green-Wave {marl.greenWaveScorePct}%</span>
                <span className="text-slate-500">·</span>
                <span>{marl.totalNetworkVehicles} vehicles</span>
              </>
            ) : (
              <>
                <span className="font-semibold text-emerald-400">LIVE SUMO J0 (TraCI)</span>
                <span className="text-slate-500">·</span>
                <span>{frame?.signal.phase.replace('_', ' ') ?? 'INIT'}</span>
                <span className="text-slate-500">·</span>
                <span>{frame?.vehicles.length ?? 0} vehicles</span>
                <span className="text-slate-500">·</span>
                <span>{frame ? frame.summary.avgSpeedKmh.toFixed(1) : '0.0'} km/h</span>
              </>
            )}
            <span className="text-slate-500">·</span>
            <span>t = {frame ? frame.simTime.toFixed(1) : '0.0'}s</span>
            {frame?.config.running === false && (
              <>
                <span className="text-slate-500">·</span>
                <span className="font-semibold text-amber-400">PAUSED</span>
              </>
            )}
            {frame?.emergencyActive && (
              <>
                <span className="text-slate-500">·</span>
                <span className="font-semibold text-rose-400">
                  EV PRIORITY {frame.emergencyActive.vehicleId}
                </span>
              </>
            )}
          </div>
        </div>

        {/* Compact Camera Quick-Toggle on Overview embedded widget */}
        {compact && !showControls && (
          <div className="absolute bottom-3 left-1/2 z-10 -translate-x-1/2 flex max-w-[95%] items-center gap-1 overflow-x-auto rounded-md border border-slate-700 bg-slate-900/92 p-1 text-[11px]">
            {(Object.keys(CAMERA_PRESETS) as CameraPreset[]).map((key) => (
              <button
                key={key}
                type="button"
                title={`Switch camera to ${CAMERA_PRESETS[key].label}`}
                onClick={() => selectPreset(key)}
                className={`inline-flex items-center gap-1 rounded px-2 py-1 font-medium whitespace-nowrap transition-colors ${
                  activePreset === key
                    ? 'bg-blue-600 text-white'
                    : 'text-slate-300 hover:bg-slate-800'
                }`}
              >
                <Camera className="h-3 w-3 shrink-0" />
                <span>{CAMERA_PRESETS[key].label}</span>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Dedicated Docked Bottom Simulation & 3D Control Toolbar (Never clipped or overlaid) */}
      {fullDockVisible && (
        <div
          data-testid="digital-twin-controls-dock"
          className="relative z-20 border-t border-slate-700 bg-slate-900 px-3 py-2.5 text-xs text-slate-100"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 pb-2">
            <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
              <SlidersHorizontal className="h-3.5 w-3.5 text-blue-400 shrink-0" />
              <span>SUMO TraCI &amp; 3D Viewport Controls</span>
            </div>
            <button
              type="button"
              onClick={() => setDockCollapsed((c) => !c)}
              title={dockCollapsed ? 'Expand simulation controls' : 'Collapse simulation controls'}
              className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:bg-slate-700 whitespace-nowrap"
            >
              {dockCollapsed ? (
                <>
                  <ChevronUp className="h-3.5 w-3.5 shrink-0" />
                  <span>Show Controls</span>
                </>
              ) : (
                <>
                  <ChevronDown className="h-3.5 w-3.5 shrink-0" />
                  <span>Hide Controls</span>
                </>
              )}
            </button>
          </div>

          {!dockCollapsed && (
            <div className="flex flex-wrap items-center gap-2 overflow-x-auto pt-1 border-t border-slate-800">
              {/* Simulation Lifecycle Controls */}
              <div className="flex flex-wrap items-center gap-1.5 border-r border-slate-700 pr-2.5">
                {onStartSimulation && (
                  <button
                    type="button"
                    onClick={onStartSimulation}
                    title="Start SUMO TraCI simulation"
                    aria-label="Start simulation"
                    className="inline-flex items-center gap-1.5 rounded bg-emerald-600 px-2.5 py-1.5 font-medium text-white hover:bg-emerald-500 whitespace-nowrap"
                  >
                    <Play className="h-3.5 w-3.5 shrink-0" />
                    <span>Start</span>
                  </button>
                )}
                {onStopSimulation && (
                  <button
                    type="button"
                    onClick={onStopSimulation}
                    title="Stop SUMO simulation and persist run metrics"
                    aria-label="Stop simulation"
                    className="inline-flex items-center gap-1.5 rounded border border-slate-600 bg-slate-800 px-2.5 py-1.5 font-medium text-slate-100 hover:bg-slate-700 whitespace-nowrap"
                  >
                    <Square className="h-3.5 w-3.5 shrink-0" />
                    <span>Stop</span>
                  </button>
                )}
                {onToggleRunning && (
                  <button
                    type="button"
                    onClick={onToggleRunning}
                    title={frame?.config.running === false ? 'Resume stepping' : 'Pause stepping'}
                    aria-label={frame?.config.running === false ? 'Resume simulation' : 'Pause simulation'}
                    className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1.5 font-medium whitespace-nowrap transition-colors ${
                      frame?.config.running === false
                        ? 'bg-emerald-600 text-white hover:bg-emerald-500'
                        : 'border border-slate-600 bg-slate-800 text-slate-100 hover:bg-slate-700'
                    }`}
                  >
                    {frame?.config.running === false ? (
                      <>
                        <Play className="h-3.5 w-3.5 shrink-0" />
                        <span>Resume</span>
                      </>
                    ) : (
                      <>
                        <Pause className="h-3.5 w-3.5 shrink-0" />
                        <span>Pause</span>
                      </>
                    )}
                  </button>
                )}
                {onResetSimulation && (
                  <button
                    type="button"
                    onClick={onResetSimulation}
                    title="Reset SUMO simulation to initial seed state"
                    aria-label="Reset simulation"
                    className="inline-flex items-center gap-1.5 rounded border border-slate-600 bg-slate-800 px-2.5 py-1.5 font-medium text-slate-100 hover:bg-slate-700 whitespace-nowrap"
                  >
                    <RotateCcw className="h-3.5 w-3.5 shrink-0" />
                    <span>Reset</span>
                  </button>
                )}
              </div>

              {/* Vehicle & Emergency Injection Actions */}
              <div className="flex flex-wrap items-center gap-1.5 border-r border-slate-700 pr-2.5">
                {onDispatchEmergency && (
                  <button
                    type="button"
                    onClick={() => onDispatchEmergency('E')}
                    title="Insert emergency ambulance vehicle into SUMO East corridor"
                    aria-label="Add Emergency Vehicle"
                    className="inline-flex items-center gap-1.5 rounded bg-rose-600 px-2.5 py-1.5 font-medium text-white hover:bg-rose-500 whitespace-nowrap shadow-xs"
                  >
                    <Siren className="h-3.5 w-3.5 shrink-0" />
                    <span>Add Emergency Vehicle</span>
                  </button>
                )}
                {onAddVehicle && (
                  <button
                    type="button"
                    onClick={() => onAddVehicle('N', 'car')}
                    title="Insert a normal passenger vehicle into SUMO North approach"
                    aria-label="Add Normal Vehicle"
                    className="inline-flex items-center gap-1.5 rounded bg-blue-600 px-2.5 py-1.5 font-medium text-white hover:bg-blue-500 whitespace-nowrap"
                  >
                    <Car className="h-3.5 w-3.5 shrink-0" />
                    <span>Add Normal Vehicle</span>
                  </button>
                )}
                {onClearVehicles && (
                  <button
                    type="button"
                    onClick={onClearVehicles}
                    title="Remove all active vehicles currently on SUMO edges"
                    aria-label="Clear Vehicles"
                    className="inline-flex items-center gap-1.5 rounded border border-amber-500/60 bg-amber-950/60 px-2.5 py-1.5 font-medium text-amber-200 hover:bg-amber-900/80 whitespace-nowrap"
                  >
                    <Trash2 className="h-3.5 w-3.5 shrink-0" />
                    <span>Clear Vehicles</span>
                  </button>
                )}
              </div>

              {/* Weather Conditions */}
              {onWeatherChange && (
                <div className="flex items-center gap-1 border-r border-slate-700 pr-2.5">
                  {(
                    [
                      ['clear', 'Clear', CloudSun],
                      ['rain', 'Rain', CloudRain],
                      ['fog', 'Fog', CloudFog],
                    ] as const
                  ).map(([w, label, WeatherIcon]) => (
                    <button
                      key={w}
                      type="button"
                      onClick={() => onWeatherChange(w)}
                      title={`Apply SUMO physical ${label.toLowerCase()} weather parameters`}
                      aria-label={`Weather: ${label}`}
                      className={`inline-flex items-center gap-1 rounded px-2.5 py-1.5 font-medium whitespace-nowrap transition-colors ${
                        currentWeather === w
                          ? 'bg-slate-100 text-slate-900'
                          : 'text-slate-300 hover:bg-slate-800'
                      }`}
                    >
                      <WeatherIcon className="h-3.5 w-3.5 shrink-0" />
                      <span>{label}</span>
                    </button>
                  ))}
                </div>
              )}

              {/* Traffic Demand Slider */}
              {onDemandChange && (
                <label
                  title="Adjust SUMO arrival demand multiplier (0.5x to 2.2x)"
                  className="flex items-center gap-2 border-r border-slate-700 pr-2.5 text-slate-200 whitespace-nowrap"
                >
                  <Gauge className="h-3.5 w-3.5 text-cyan-400 shrink-0" />
                  <span>Demand</span>
                  <input
                    type="range"
                    aria-label="Traffic Demand Control"
                    min={0.5}
                    max={2.2}
                    step={0.1}
                    value={currentDemand}
                    onChange={(e) => onDemandChange(Number(e.target.value))}
                    className="w-20 accent-cyan-400 cursor-pointer"
                  />
                  <span className="font-mono text-[11px] tabular-nums text-cyan-300">
                    {currentDemand.toFixed(1)}×
                  </span>
                </label>
              )}

              {/* Camera Presets */}
              <div className="flex flex-wrap items-center gap-1 border-r border-slate-700 pr-2.5">
                {(Object.keys(CAMERA_PRESETS) as CameraPreset[]).map((key) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => selectPreset(key)}
                    title={`Move 3D camera to ${CAMERA_PRESETS[key].label}`}
                    className={`inline-flex items-center gap-1 rounded px-2.5 py-1.5 font-medium whitespace-nowrap transition-colors ${
                      activePreset === key
                        ? 'bg-blue-600 text-white'
                        : 'text-slate-300 hover:bg-slate-800'
                    }`}
                  >
                    <Camera className="h-3.5 w-3.5 shrink-0" />
                    <span>{CAMERA_PRESETS[key].label}</span>
                  </button>
                ))}
              </div>

              {/* Controller Selector */}
              {onControllerChange && (
                <select
                  aria-label="Active signal controller"
                  value={frame?.config.controller ?? 'gnn_ppo'}
                  onChange={(e) => onControllerChange(e.target.value as ControllerType)}
                  className="rounded border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-100 focus:outline-none focus:ring-1 focus:ring-blue-500"
                >
                  <option value="fixed_time">Fixed-Time</option>
                  <option value="actuated">Rule-Based Actuated</option>
                  <option value="dqn">DQN Controller</option>
                  <option value="ppo">PPO Controller</option>
                  <option value="gnn_ppo">GNN + LSTM + PPO (MARL)</option>
                </select>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
