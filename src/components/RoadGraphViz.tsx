import React, { useState } from 'react';
import {
  GNNStateSnapshot,
  MARLJunctionId,
  MARLNetworkSnapshot,
  SignalPhaseId,
} from '../shared/types.ts';

interface RoadGraphVizProps {
  gnn: GNNStateSnapshot | null;
  marlNetwork?: MARLNetworkSnapshot | null;
}

const GRID_COORDS: Record<MARLJunctionId, { x: number; y: number }> = {
  J0: { x: 68, y: 78 },
  J1: { x: 240, y: 78 },
  J2: { x: 412, y: 78 },
  J3: { x: 68, y: 238 },
  J4: { x: 240, y: 238 },
  J5: { x: 412, y: 238 },
};

function phaseBadgeStyle(phase: SignalPhaseId): { bg: string; short: string } {
  switch (phase) {
    case 'NS_GREEN':
      return { bg: '#059669', short: 'NS-G' };
    case 'NS_YELLOW':
      return { bg: '#d97706', short: 'NS-Y' };
    case 'EW_GREEN':
      return { bg: '#1d4ed8', short: 'EW-G' };
    case 'EW_YELLOW':
      return { bg: '#d97706', short: 'EW-Y' };
  }
}

export const RoadGraphViz: React.FC<RoadGraphVizProps> = ({ gnn, marlNetwork }) => {
  const [viewMode, setViewMode] = useState<'marl_grid' | 'j0_detail'>('marl_grid');

  if (!gnn && !marlNetwork) {
    return (
      <div className="flex h-64 items-center justify-center rounded-lg border border-slate-200 bg-white text-sm text-slate-500">
        Awaiting live spatial graph state...
      </div>
    );
  }

  const showGrid = viewMode === 'marl_grid' && Boolean(marlNetwork);

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-5">
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            {showGrid
              ? 'Multi-Intersection 2×3 MARL + Inter-Junction GNN Graph (6 Connected Intersections)'
              : 'Junction J0 Approach Sensor Graph (5-Node 2-Layer GCN)'}
          </h3>
          <p className="text-xs text-slate-500">
            {showGrid && marlNetwork
              ? `6 interacting signalized junctions (J0–J5) · 14 bidirectional arterial links · ${marlNetwork.modeLabel} · GCN ${marlNetwork.gnnMessagePassingMs.toFixed(2)} ms`
              : `5 nodes (J0 + 4 approach sensors) · 8 directed edges · Inference ${gnn ? gnn.inferenceTimeMs.toFixed(2) : '0.00'} ms`}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {showGrid && marlNetwork ? (
            <div className="flex items-center gap-3 text-xs font-mono tabular-nums text-slate-600">
              <span>Green-Wave Sync: {marlNetwork.greenWaveScorePct}%</span>
              <span aria-hidden="true">·</span>
              <span>Network Veh: {marlNetwork.totalNetworkVehicles}</span>
              <span aria-hidden="true">·</span>
              <span>λ_coop: {marlNetwork.coopWeight.toFixed(2)}</span>
            </div>
          ) : gnn ? (
            <div className="flex items-center gap-3 text-xs font-mono tabular-nums text-slate-600">
              <span>N/S Pressure: {gnn.nsSpatialScore.toFixed(3)}</span>
              <span aria-hidden="true">·</span>
              <span>E/W Pressure: {gnn.ewSpatialScore.toFixed(3)}</span>
            </div>
          ) : null}

          <div className="inline-flex rounded-md border border-slate-200 bg-slate-50 p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setViewMode('marl_grid')}
              className={`rounded px-2.5 py-1 font-medium transition-colors ${
                showGrid
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              6-Junction GNN Grid (J0–J5)
            </button>
            <button
              type="button"
              onClick={() => setViewMode('j0_detail')}
              className={`rounded px-2.5 py-1 font-medium transition-colors ${
                !showGrid
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              J0 Sensors (5-Node)
            </button>
          </div>
        </div>
      </div>

      {showGrid && marlNetwork ? (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* 6-Intersection 2×3 SVG Graph with 14 Bidirectional Arterial Links */}
          <div className="lg:col-span-6 flex flex-col items-center justify-center rounded-md border border-slate-200 bg-slate-50 p-4">
            <svg viewBox="0 0 480 316" className="w-full max-w-[480px] h-auto">
              <defs>
                <marker
                  id="arrow-green"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="5"
                  markerHeight="5"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669" />
                </marker>
                <marker
                  id="arrow-amber"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="5"
                  markerHeight="5"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706" />
                </marker>
                <marker
                  id="arrow-red"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="5"
                  markerHeight="5"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626" />
                </marker>
              </defs>

              {/* 14 Bidirectional Inter-Intersection Arterial Links */}
              {marlNetwork.links.map((link) => {
                const a = GRID_COORDS[link.from];
                const b = GRID_COORDS[link.to];
                const dx = b.x - a.x;
                const dy = b.y - a.y;
                const len = Math.hypot(dx, dy) || 1;
                const ux = dx / len;
                const uy = dy / len;
                const nx = -uy * 9;
                const ny = ux * 9;

                const pad = 31;
                const x1 = a.x + ux * pad + nx;
                const y1 = a.y + uy * pad + ny;
                const x2 = b.x - ux * pad + nx;
                const y2 = b.y - uy * pad + ny;

                const mx = (x1 + x2) / 2;
                const my = (y1 + y2) / 2;

                const severity =
                  link.spillbackRatio >= 0.65
                    ? { color: '#dc2626', marker: 'url(#arrow-red)' }
                    : link.spillbackRatio >= 0.35
                      ? { color: '#d97706', marker: 'url(#arrow-amber)' }
                      : { color: '#059669', marker: 'url(#arrow-green)' };

                const strokeWidth = 1.9 + link.spillbackRatio * 3.2;

                return (
                  <g key={link.id}>
                    <line
                      x1={x1}
                      y1={y1}
                      x2={x2}
                      y2={y2}
                      stroke={severity.color}
                      strokeWidth={strokeWidth}
                      strokeDasharray={link.greenWaveSynced ? undefined : '4 3'}
                      markerEnd={severity.marker}
                      opacity={0.9}
                    />
                    <rect
                      x={mx - 24}
                      y={my - 7}
                      width={48}
                      height={14}
                      rx={3}
                      fill="#ffffff"
                      stroke="#e2e8f0"
                    />
                    <text
                      x={mx}
                      y={my + 2.5}
                      textAnchor="middle"
                      className="fill-slate-700 font-mono text-[7.5px]"
                    >
                      {link.platoonFlowVph}
                    </text>
                  </g>
                );
              })}

              {/* 6 Interacting MARL Signalized Junction Nodes */}
              {marlNetwork.junctions.map((j) => {
                const pt = GRID_COORDS[j.id];
                const badge = phaseBadgeStyle(j.phase);
                const haloR = 30 + Math.min(13, j.neighborMessageNorm * 8.5);
                return (
                  <g key={j.id}>
                    <circle
                      cx={pt.x}
                      cy={pt.y}
                      r={haloR}
                      fill={j.emergencyWaveActive ? '#dc2626' : badge.bg}
                      opacity={0.14}
                    />
                    <circle
                      cx={pt.x}
                      cy={pt.y}
                      r={26}
                      fill={j.id === 'J1' || j.id === 'J4' ? '#0f172a' : '#1e293b'}
                      stroke={j.emergencyWaveActive ? '#dc2626' : badge.bg}
                      strokeWidth={3.2}
                    />
                    <text
                      x={pt.x}
                      y={pt.y - 6}
                      textAnchor="middle"
                      className="fill-white font-mono text-[11.5px] font-semibold"
                    >
                      {j.id}
                    </text>
                    <text
                      x={pt.x}
                      y={pt.y + 6}
                      textAnchor="middle"
                      className="fill-slate-200 font-mono text-[8px]"
                    >
                      {badge.short} · {j.phaseElapsedSec.toFixed(0)}s
                    </text>
                    <text
                      x={pt.x}
                      y={pt.y + 17}
                      textAnchor="middle"
                      className="fill-slate-300 font-mono text-[7.5px]"
                    >
                      q:{(j.nsQueue + j.ewQueue).toFixed(0)}
                    </text>
                  </g>
                );
              })}
            </svg>

            <div className="mt-2 flex flex-wrap items-center justify-center gap-4 text-[11px] text-slate-600">
              <span>Edge labels: platoon flow (vph)</span>
              <span>Solid arrow: green-wave synced</span>
              <span>Hub nodes J1 &amp; J4 aggregate 3 neighbors each</span>
            </div>
          </div>

          {/* Live 6-Intersection MARL Agent Coordination Table */}
          <div className="lg:col-span-6 overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-2 font-medium">Agent</th>
                  <th className="py-2 px-2 font-medium">Phase</th>
                  <th className="py-2 px-2 font-medium text-right">NS / EW Q</th>
                  <th className="py-2 px-2 font-medium text-right">GNN ||m||</th>
                  <th className="py-2 px-2 font-medium text-right">r_local</th>
                  <th className="py-2 px-2 font-medium text-right">r_coop</th>
                  <th className="py-2 pl-2 font-medium">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {marlNetwork.junctions.map((j) => {
                  const badge = phaseBadgeStyle(j.phase);
                  return (
                    <tr key={j.id} className="hover:bg-slate-50">
                      <td className="py-2 pr-2 font-sans">
                        <div className="font-semibold text-slate-900">{j.id}</div>
                        <div className="text-[10px] text-slate-500">
                          {j.avgSpeedKmh.toFixed(1)} km/h
                        </div>
                      </td>
                      <td className="py-2 px-2">
                        <span
                          className="inline-block rounded px-1.5 py-0.5 text-[10px] font-semibold text-white"
                          style={{ backgroundColor: badge.bg }}
                        >
                          {badge.short}
                        </span>
                      </td>
                      <td className="py-2 px-2 text-right text-slate-800">
                        {j.nsQueue.toFixed(1)} / {j.ewQueue.toFixed(1)}
                      </td>
                      <td className="py-2 px-2 text-right text-blue-700 font-medium">
                        {j.neighborMessageNorm.toFixed(2)}
                      </td>
                      <td className="py-2 px-2 text-right text-slate-600">
                        {j.localReward.toFixed(2)}
                      </td>
                      <td className="py-2 px-2 text-right font-semibold text-slate-900">
                        {j.cooperativeReward.toFixed(2)}
                      </td>
                      <td className="py-2 pl-2 text-[11px] text-slate-700">
                        {j.emergencyWaveActive ? 'EV_WAVE' : j.lastAction}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>

            <div className="mt-3 rounded-md border border-slate-100 bg-slate-50 p-3 text-[11px] text-slate-600 leading-relaxed">
              <span className="font-semibold text-slate-800">6-Junction GNN Message Passing:</span>{' '}
              Normalized Laplacian GCN passes 2-hop spatial embeddings across{' '}
              <code className="font-mono">J0↔J1↔J2</code>,{' '}
              <code className="font-mono">J3↔J4↔J5</code>, and vertical links{' '}
              <code className="font-mono">J0↔J3, J1↔J4, J2↔J5</code>, optimizing cooperative
              reward <code className="font-mono">r_coop(i) = r_local(i) + 0.35 · mean_N(i)[r_local]</code>.
            </div>
          </div>
        </div>
      ) : gnn ? (
        (() => {
          const nodeMap = new Map(gnn.nodes.map((n) => [n.id, n]));
          const inboundEdges = gnn.edges.filter((e) => e.target === 'J0');
          return (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              <div className="lg:col-span-6 flex items-center justify-center rounded-md border border-slate-200 bg-slate-50 p-4">
                <svg viewBox="0 0 360 320" className="w-full max-w-[360px] h-auto">
                  {inboundEdges.map((edge) => {
                    const src = nodeMap.get(edge.source);
                    const dst = nodeMap.get(edge.target);
                    if (!src || !dst) return null;
                    const x1 = (src.x / 100) * 300 + 30;
                    const y1 = (src.y / 100) * 260 + 30;
                    const x2 = (dst.x / 100) * 300 + 30;
                    const y2 = (dst.y / 100) * 260 + 30;
                    const stroke =
                      edge.congestionRatio >= 0.65
                        ? '#dc2626'
                        : edge.congestionRatio >= 0.35
                          ? '#d97706'
                          : '#059669';
                    const strokeWidth = 2.5 + edge.congestionRatio * 5;
                    const mx = (x1 + x2) / 2;
                    const my = (y1 + y2) / 2;
                    return (
                      <g key={edge.id}>
                        <line
                          x1={x1}
                          y1={y1}
                          x2={x2}
                          y2={y2}
                          stroke={stroke}
                          strokeWidth={strokeWidth}
                          strokeLinecap="round"
                          opacity={0.85}
                        />
                        <rect
                          x={mx - 34}
                          y={my - 10}
                          width={68}
                          height={18}
                          rx={3}
                          fill="#ffffff"
                          stroke="#e2e8f0"
                        />
                        <text
                          x={mx}
                          y={my + 3}
                          textAnchor="middle"
                          className="fill-slate-700 font-mono text-[9px]"
                        >
                          {edge.trafficFlowVph} vph
                        </text>
                      </g>
                    );
                  })}

                  {gnn.nodes.map((node) => {
                    const cx = (node.x / 100) * 300 + 30;
                    const cy = (node.y / 100) * 260 + 30;
                    const isCenter = node.id === 'J0';
                    const r = isCenter ? 26 : 21;
                    const fill = isCenter ? '#0f172a' : '#1d4ed8';
                    return (
                      <g key={node.id}>
                        <circle
                          cx={cx}
                          cy={cy}
                          r={r + node.attentionScore * 14}
                          fill={fill}
                          opacity={0.12}
                        />
                        <circle
                          cx={cx}
                          cy={cy}
                          r={r}
                          fill={fill}
                          stroke="#ffffff"
                          strokeWidth={2}
                        />
                        <text
                          x={cx}
                          y={cy - 2}
                          textAnchor="middle"
                          className="fill-white font-mono text-[11px] font-semibold"
                        >
                          {node.id}
                        </text>
                        <text
                          x={cx}
                          y={cy + 11}
                          textAnchor="middle"
                          className="fill-slate-200 font-mono text-[9px]"
                        >
                          q:{node.features.queueLength}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              </div>

              <div className="lg:col-span-6 overflow-x-auto">
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-2 pr-3 font-medium">Node</th>
                      <th className="py-2 px-2 font-medium text-right">Veh</th>
                      <th className="py-2 px-2 font-medium text-right">Queue</th>
                      <th className="py-2 px-2 font-medium text-right">Speed</th>
                      <th className="py-2 px-2 font-medium text-right">Attn α</th>
                      <th className="py-2 pl-2 font-medium">GCN Embedding h(2)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {gnn.nodes.map((node) => (
                      <tr key={node.id} className="hover:bg-slate-50">
                        <td className="py-2 pr-3 font-sans font-medium text-slate-900">
                          {node.id}
                        </td>
                        <td className="py-2 px-2 text-right text-slate-700">
                          {node.features.vehicleCount}
                        </td>
                        <td className="py-2 px-2 text-right text-slate-900 font-medium">
                          {node.features.queueLength}
                        </td>
                        <td className="py-2 px-2 text-right text-slate-700">
                          {node.features.avgSpeedKmh.toFixed(1)}
                        </td>
                        <td className="py-2 px-2 text-right text-blue-700 font-medium">
                          {node.attentionScore.toFixed(3)}
                        </td>
                        <td className="py-2 pl-2 text-[11px] text-slate-500">
                          [{node.embedding.map((v) => v.toFixed(2)).join(', ')}]
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          );
        })()
      ) : null}
    </div>
  );
};
