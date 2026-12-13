import React, { useMemo, useState } from 'react';
import {
  AdvancedMarker,
  APIProvider,
  InfoWindow,
  Map as GoogleMap,
  Pin,
  useAdvancedMarkerRef,
} from '@vis.gl/react-google-maps';
import {
  ApproachId,
  MARLJunctionState,
  SignalPhaseId,
  SimulationTickFrame,
} from '../shared/types.ts';

interface CorridorGeoMapProps {
  frame: SimulationTickFrame | null;
  heightClass?: string;
}

// Reference intersection anchor coordinate (San Jose / Bay Area academic reference aligned with PEMS-BAY study region)
const INTERSECTION_ANCHOR = { lat: 37.3382, lng: -121.8863 };
const METERS_PER_DEG_LAT = 111320;
const METERS_PER_DEG_LNG = 111320 * Math.cos((INTERSECTION_ANCHOR.lat * Math.PI) / 180);

// Scene grid spacing is 120 m while real geospatial grid spacing is 200 m -> scale factor 200/120
const SCENE_TO_GEO_SCALE = 200 / 120;

function projectMetersToLatLng(xMeters: number, zMeters: number): { lat: number; lng: number } {
  return {
    lat: INTERSECTION_ANCHOR.lat - zMeters / METERS_PER_DEG_LAT,
    lng: INTERSECTION_ANCHOR.lng + xMeters / METERS_PER_DEG_LNG,
  };
}

// Center the map at the midpoint of the 2×3 6-intersection grid (+200m East, +100m South)
const GRID_CENTER = projectMetersToLatLng(200, 100);

function junctionPinColors(phase: SignalPhaseId, emergencyWave: boolean) {
  if (emergencyWave) return { bg: '#dc2626', border: '#991b1b' };
  switch (phase) {
    case 'NS_GREEN':
      return { bg: '#059669', border: '#065f46' };
    case 'EW_GREEN':
      return { bg: '#1d4ed8', border: '#1e3a8a' };
    default:
      return { bg: '#d97706', border: '#92400e' };
  }
}

interface ApproachSensorMarkerProps {
  id: ApproachId;
  label: string;
  position: { lat: number; lng: number };
  queue: number;
  speedKmh: number;
  waitSec: number;
  signalColor: 'green' | 'yellow' | 'red';
}

const ApproachSensorMarker: React.FC<ApproachSensorMarkerProps> = ({
  id,
  label,
  position,
  queue,
  speedKmh,
  waitSec,
  signalColor,
}) => {
  const [open, setOpen] = useState(false);
  const [markerRef, marker] = useAdvancedMarkerRef();

  const pinBg =
    signalColor === 'green' ? '#059669' : signalColor === 'yellow' ? '#d97706' : '#dc2626';
  const pinBorder =
    signalColor === 'green' ? '#065f46' : signalColor === 'yellow' ? '#92400e' : '#991b1b';

  return (
    <>
      <AdvancedMarker
        ref={markerRef}
        position={position}
        title={`${label} Approach Detector (J0 · ${id}_in)`}
        onClick={() => setOpen((prev) => !prev)}
      >
        <Pin
          background={pinBg}
          borderColor={pinBorder}
          glyphColor="#ffffff"
          glyphText={id}
          scale={0.72}
        />
      </AdvancedMarker>
      {open && marker && (
        <InfoWindow anchor={marker} maxWidth={220} onCloseClick={() => setOpen(false)}>
          <div className="text-xs text-slate-800 space-y-1 p-0.5">
            <div className="font-semibold text-slate-900">
              J0 · {label} Approach ({id}_in)
            </div>
            <div className="font-mono text-[11px] tabular-nums">
              Signal: <span className="uppercase font-semibold">{signalColor}</span>
            </div>
            <div className="font-mono text-[11px] tabular-nums">
              Queue: {queue} veh · Wait: {waitSec.toFixed(1)}s
            </div>
            <div className="font-mono text-[11px] tabular-nums">
              Mean Speed: {speedKmh.toFixed(1)} km/h
            </div>
          </div>
        </InfoWindow>
      )}
    </>
  );
};

interface MARLJunctionMarkerProps {
  junction: MARLJunctionState;
  controllerLabel: string;
}

const MARLJunctionMarker: React.FC<MARLJunctionMarkerProps> = ({ junction, controllerLabel }) => {
  const [open, setOpen] = useState(false);
  const [markerRef, marker] = useAdvancedMarkerRef();
  const position = useMemo(
    () => projectMetersToLatLng(junction.offsetMetersX, junction.offsetMetersZ),
    [junction.offsetMetersX, junction.offsetMetersZ]
  );
  const colors = junctionPinColors(junction.phase, junction.emergencyWaveActive);

  return (
    <>
      <AdvancedMarker
        ref={markerRef}
        position={position}
        title={`${junction.label} · ${junction.phase}`}
        onClick={() => setOpen((prev) => !prev)}
      >
        <Pin
          background={colors.bg}
          borderColor={colors.border}
          glyphColor="#ffffff"
          glyphText={junction.id}
          scale={junction.id === 'J1' || junction.id === 'J4' ? 1.15 : 1.05}
        />
      </AdvancedMarker>
      {open && marker && (
        <InfoWindow anchor={marker} maxWidth={250} onCloseClick={() => setOpen(false)}>
          <div className="text-xs text-slate-800 space-y-1 p-0.5">
            <div className="font-semibold text-slate-900">{junction.label} (MARL + GNN Agent)</div>
            <div className="font-mono text-[11px]">
              Phase: {junction.phase} ({junction.phaseElapsedSec.toFixed(0)}s) · {controllerLabel}
            </div>
            <div className="font-mono text-[11px] tabular-nums">
              Queues: NS {junction.nsQueue.toFixed(1)} · EW {junction.ewQueue.toFixed(1)} veh
            </div>
            <div className="font-mono text-[11px] tabular-nums">
              Speed: {junction.avgSpeedKmh.toFixed(1)} km/h · GNN ||m||:{' '}
              {junction.neighborMessageNorm.toFixed(2)}
            </div>
            <div className="font-mono text-[11px] tabular-nums">
              r_local: {junction.localReward.toFixed(2)} · r_coop:{' '}
              {junction.cooperativeReward.toFixed(2)}
            </div>
            <div className="text-[10px] text-slate-500">
              Coupled 6-intersection 2×3 MARL+GNN simulation overlay.
            </div>
          </div>
        </InfoWindow>
      )}
    </>
  );
};

export function hasValidGoogleMapsKey(rawKey?: string): boolean {
  if (!rawKey) return false;
  const trimmed = rawKey.trim();
  if (!trimmed || trimmed.length < 12) return false;
  return !trimmed.startsWith('YOUR_') && !trimmed.includes('CHANGE_ME');
}

export const CorridorGeoMap: React.FC<CorridorGeoMapProps> = ({
  frame,
  heightClass = 'h-[520px]',
}) => {
  const rawApiKey = import.meta.env.VITE_GOOGLE_MAPS_API_KEY as string | undefined;
  const [mapsRuntimeError, setMapsRuntimeError] = React.useState(false);

  React.useEffect(() => {
    const onQuota = () => setMapsRuntimeError(true);
    const w = window as unknown as { gm_authFailure?: () => void };
    const prevAuth = w.gm_authFailure;
    w.gm_authFailure = () => {
      setMapsRuntimeError(true);
      if (typeof prevAuth === 'function') prevAuth();
    };
    window.addEventListener('gmp-quota-exceeded', onQuota);
    return () => {
      window.removeEventListener('gmp-quota-exceeded', onQuota);
      w.gm_authFailure = prevAuth;
    };
  }, []);

  const apiKey = hasValidGoogleMapsKey(rawApiKey) && !mapsRuntimeError ? rawApiKey!.trim() : '';

  const approachCoords = useMemo(
    () => ({
      N: projectMetersToLatLng(0, -65),
      S: projectMetersToLatLng(0, 65),
      E: projectMetersToLatLng(65, 0),
      W: projectMetersToLatLng(-65, 0),
    }),
    []
  );

  const j0Vehicles = frame?.vehicles ?? [];
  const corridorVehicles = frame?.marlNetwork?.corridorVehicles ?? [];
  const approaches = frame?.approaches;
  const marlJunctions = frame?.marlNetwork?.junctions ?? [];

  if (!apiKey) {
    const nsCol = frame?.signal.nsColor ?? 'green';
    const ewCol = frame?.signal.ewColor ?? 'red';
    const colorHex = (c: string) => (c === 'green' ? '#10b981' : c === 'yellow' ? '#f59e0b' : '#ef4444');
    return (
      <div className={`${heightClass} flex flex-col overflow-hidden rounded-lg border border-slate-200 bg-white`}>
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50 px-4 py-2 text-xs">
          <div className="font-semibold text-slate-900">
            Offline Geospatial Corridor Fallback (SUMO J0 Synchronized)
          </div>
          <span className="rounded bg-slate-200 px-2 py-0.5 font-mono text-[10px] font-medium text-slate-700">
            Maps API Unavailable · 3D-Only Active
          </span>
        </div>
        <div className="relative flex-1 bg-slate-900 p-3">
          <svg viewBox="-130 -130 260 260" className="h-full w-full rounded bg-slate-950">
            <rect x="-130" y="-12" width="260" height="24" fill="#1e293b" />
            <rect x="-12" y="-130" width="24" height="260" fill="#1e293b" />
            <line x1="-130" y1="0" x2="130" y2="0" stroke="#475569" strokeDasharray="4 4" strokeWidth="1" />
            <line x1="0" y1="-130" x2="0" y2="130" stroke="#475569" strokeDasharray="4 4" strokeWidth="1" />
            <rect x="-14" y="-14" width="28" height="28" rx="3" fill="#0f172a" stroke="#64748b" strokeWidth="1.2" />
            <circle cx="0" cy="-16" r="4.5" fill={colorHex(nsCol)} />
            <circle cx="0" cy="16" r="4.5" fill={colorHex(nsCol)} />
            <circle cx="16" cy="0" r="4.5" fill={colorHex(ewCol)} />
            <circle cx="-16" cy="0" r="4.5" fill={colorHex(ewCol)} />
            {j0Vehicles.map((veh) => {
              const fill =
                veh.type === 'emergency' ? '#ef4444' : veh.type === 'bus' ? '#f59e0b' : veh.speed < 0.8 ? '#f87171' : '#38bdf8';
              return (
                <circle
                  key={veh.id}
                  cx={Math.max(-124, Math.min(124, veh.x))}
                  cy={Math.max(-124, Math.min(124, veh.z))}
                  r={veh.type === 'emergency' ? 4.8 : 3.2}
                  fill={fill}
                  stroke="#ffffff"
                  strokeWidth="0.8"
                />
              );
            })}
          </svg>
          <div className="pointer-events-none absolute bottom-5 left-5 right-5 flex flex-wrap items-center justify-between rounded bg-slate-900/90 px-3 py-1.5 font-mono text-[11px] text-slate-200">
            <span>J0 Synced: {j0Vehicles.length} veh · NS={nsCol.toUpperCase()} EW={ewCol.toUpperCase()}</span>
            <span className="text-slate-400">Set VITE_GOOGLE_MAPS_API_KEY for satellite map</span>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="overflow-hidden rounded-lg border border-slate-200 bg-white">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-2.5 text-xs">
        <div className="font-semibold text-slate-900">
          Geospatial 2×3 Multi-Intersection GNN Grid (J0–J5 Live Telemetry)
        </div>
        <div className="font-mono text-[11px] text-slate-500 tabular-nums">
          6 coupled junctions · Green-Wave {frame?.marlNetwork?.greenWaveScorePct ?? 0}% ·{' '}
          {j0Vehicles.length + corridorVehicles.length} active vehicles
        </div>
      </div>

      {/* Explicit container height prevents 0x0 collapse (CF2) */}
      <div className={`${heightClass} w-full`}>
        <APIProvider apiKey={apiKey} libraries={['marker']} language="en" region="US">
          <GoogleMap
            mapId="DEMO_MAP_ID"
            internalUsageAttributionIds={['gmp_mcp_codeassist_v1_aistudio']}
            defaultCenter={GRID_CENTER}
            defaultZoom={15}
            gestureHandling="greedy"
            disableDefaultUI={false}
          >
            {/* 6 Coupled Multi-Intersection MARL Signalized Junctions (J0..J5) */}
            {marlJunctions.map((j) => (
              <MARLJunctionMarker
                key={j.id}
                junction={j}
                controllerLabel={frame?.config.controller ?? 'gnn_ppo'}
              />
            ))}

            {/* Four Approach Loop-Detector Nodes around Primary Junction J0 */}
            {approaches && (
              <>
                <ApproachSensorMarker
                  id="N"
                  label="North"
                  position={approachCoords.N}
                  queue={approaches.N.queueLength}
                  speedKmh={approaches.N.avgSpeedKmh}
                  waitSec={approaches.N.avgWaitingTimeSec}
                  signalColor={approaches.N.signalColor}
                />
                <ApproachSensorMarker
                  id="S"
                  label="South"
                  position={approachCoords.S}
                  queue={approaches.S.queueLength}
                  speedKmh={approaches.S.avgSpeedKmh}
                  waitSec={approaches.S.avgWaitingTimeSec}
                  signalColor={approaches.S.signalColor}
                />
                <ApproachSensorMarker
                  id="E"
                  label="East"
                  position={approachCoords.E}
                  queue={approaches.E.queueLength}
                  speedKmh={approaches.E.avgSpeedKmh}
                  waitSec={approaches.E.avgWaitingTimeSec}
                  signalColor={approaches.E.signalColor}
                />
                <ApproachSensorMarker
                  id="W"
                  label="West"
                  position={approachCoords.W}
                  queue={approaches.W.queueLength}
                  speedKmh={approaches.W.avgSpeedKmh}
                  waitSec={approaches.W.avgWaitingTimeSec}
                  signalColor={approaches.W.signalColor}
                />
              </>
            )}

            {/* Live Simulated Vehicles across J0 and Connected Corridor Junctions J1–J5 */}
            {j0Vehicles.map((veh) => {
              const pos = projectMetersToLatLng(veh.x, veh.z);
              const isEmergency = veh.type === 'emergency';
              const isBus = veh.type === 'bus';
              const dotClass = isEmergency
                ? 'h-3.5 w-3.5 rounded-full bg-rose-600 ring-2 ring-white shadow'
                : isBus
                  ? 'h-3 w-3 rounded-sm bg-amber-600 ring-1 ring-white shadow-xs'
                  : 'h-2.5 w-2.5 rounded-full bg-blue-700 ring-1 ring-white';
              return (
                <AdvancedMarker
                  key={veh.id}
                  position={pos}
                  title={`${veh.id} (${veh.type}) · ${(veh.speed * 3.6).toFixed(1)} km/h`}
                >
                  <div className={dotClass} />
                </AdvancedMarker>
              );
            })}

            {corridorVehicles.map((veh) => {
              const pos = projectMetersToLatLng(
                veh.x * SCENE_TO_GEO_SCALE,
                veh.z * SCENE_TO_GEO_SCALE
              );
              const isBus = veh.type === 'bus';
              const dotClass = isBus
                ? 'h-2.5 w-2.5 rounded-sm bg-amber-600 ring-1 ring-white'
                : 'h-2 w-2 rounded-full bg-indigo-600 ring-1 ring-white';
              return (
                <AdvancedMarker
                  key={veh.id}
                  position={pos}
                  title={`${veh.id} (${veh.type}) · ${(veh.speed * 3.6).toFixed(1)} km/h`}
                >
                  <div className={dotClass} />
                </AdvancedMarker>
              );
            })}
          </GoogleMap>
        </APIProvider>
      </div>
    </div>
  );
};
