import { useEffect, useState } from 'react';
import { Activity, Download, GitCompare, Network, Play, Square } from 'lucide-react';
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';

const DEFAULT_SERVICE = 'http://127.0.0.1:8001';
const service = (import.meta.env.VITE_RESEARCH_SERVICE_URL || DEFAULT_SERVICE).replace(/\/$/, '');
const socket = service.replace(/^http/, 'ws') + '/ws/research';

const LABELS: Record<string, string> = {
  max_pressure: 'Max-Pressure',
  fixed_time: 'Fixed-Time',
  predictive_pressure: 'Predictive Max-Pressure',
  guarded_pressure: 'Predictive + spillback guard',
  gated_pressure: 'Confidence-gated Max-Pressure',
  local_ppo: 'Local PPO',
  gnn_persistence_ppo: 'GNN + persistence + PPO',
  gnn_lstm_ppo: 'GNN + LSTM + PPO',
  dueling_ddqn: 'Dueling DDQN',
  mplight_style: 'MPLight-style baseline',
};
const SCENARIOS = [
  ['normal', 'Normal demand'], ['surge', 'Demand surge'],
  ['incident', 'Lane capacity restriction'], ['rain', 'Rain speed profile'],
] as const;

interface Junction {
  junction: string;
  x: number;
  y: number;
  phase: number;
  stage: string;
  target_phase: number;
  measured_queue: number;
  forecast_queue: number | null;
  forecast_lanes_used: number;
  full_lanes_ahead: boolean;
  reason: string;
  switched_this_interval: boolean;
}
interface Frame {
  seed: number;
  controller: string;
  scenario: string;
  time_sec: number;
  completed_after_interval: number;
  forecast_checkpoint: string | null;
  controller_checkpoint: string | null;
  forecast_gate: string | null;
  incident_lane: string | null;
  junctions: Junction[];
}
interface Metrics {
  controller: string;
  completed_travel_sec: number | null;
  completed_wait_sec: number | null;
  mean_queue: number;
  finished: number;
  departed_unfinished: number;
  waiting_to_enter: number;
  fuel_kg: number;
  co2_kg: number;
  receiving_lane_seconds_at_capacity: number;
  completion_fraction: number | null;
  full_duration: boolean;
}
interface Status {
  run_id: string | null;
  status: string;
  error: string | null;
  latest: Frame | null;
  completed: Metrics[];
}
interface Replay {
  metrics: Metrics;
  frames: Frame[];
}
interface Options {
  controllers: string[];
  forecast_available: boolean;
}

function useStudyConnection() {
  const [status, setStatus] = useState<Status | null>(null);
  const [options, setOptions] = useState<Options | null>(null);
  const [connected, setConnected] = useState(false);
  useEffect(() => {
    let stopped = false;
    let retry: ReturnType<typeof setTimeout>;
    let stream: WebSocket;
    const loadOptions = async () => {
      try {
        const response = await fetch(`${service}/api/research/options`);
        if (response.ok && !stopped) setOptions(await response.json());
      } catch {
        if (!stopped) setOptions(null);
      }
    };
    function connect() {
      stream = new WebSocket(socket);
      stream.onopen = () => {
        if (!stopped) setConnected(true);
        void loadOptions();
      };
      stream.onmessage = (event) => { if (!stopped) setStatus(JSON.parse(event.data)); };
      stream.onclose = () => {
        if (stopped) return;
        setConnected(false);
        retry = setTimeout(connect, 2000);
      };
    }
    connect();
    return () => {
      stopped = true;
      clearTimeout(retry);
      stream?.close();
    };
  }, []);
  return { status, options, connected };
}

const value = (n: number | null, units = '') => n === null ? '—' : n.toFixed(1) + units;
const control = 'h-10 rounded-lg border border-slate-300 bg-white px-3 text-sm text-slate-800';

function JunctionNetwork({ frame }: { frame: Frame }) {
  const mapOrder = [...frame.junctions].sort((a, b) => (b.y - a.y) || (a.x - b.x));
  return (
    <section aria-label="Six connected four-way intersections" className="relative overflow-hidden rounded-2xl border border-slate-200 bg-slate-100 p-3 sm:p-6">
      <div className="pointer-events-none absolute inset-x-[17%] top-[26%] h-2 bg-slate-300" />
      <div className="pointer-events-none absolute inset-x-[17%] top-[74%] h-2 bg-slate-300" />
      {[17, 50, 83].map((left) => <div key={left} className="pointer-events-none absolute inset-y-[15%] w-2 bg-slate-300" style={{ left: `${left}%` }} />)}
      <div className="relative grid grid-cols-3 gap-2 sm:gap-5">
        {mapOrder.map((junction) => (
          <article key={junction.junction} className="rounded-xl border border-slate-200 bg-white p-2 shadow-sm sm:p-4">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-1">
              <h3 className="font-semibold text-slate-900">{junction.junction}</h3>
              <span className={`rounded-full px-2 py-1 text-[11px] font-medium ${junction.stage === 'green' ? 'bg-emerald-100 text-emerald-800' : 'bg-amber-100 text-amber-900'}`}>
                {junction.stage === 'green' ? (junction.phase === 1 ? 'NS green' : 'EW green') : junction.stage}
              </span>
            </div>
            <dl className="grid grid-cols-1 gap-2 text-xs lg:grid-cols-2">
              <div><dt className="text-slate-600">Measured</dt><dd className="text-lg font-semibold tabular-nums">{junction.measured_queue}</dd></div>
              <div><dt className="text-slate-600">Forecast +10 s</dt><dd className="text-lg font-semibold tabular-nums text-teal-700">{value(junction.forecast_queue)}</dd></div>
            </dl>
            <p className="mt-2 break-words text-xs capitalize text-slate-600">
              {junction.reason}{junction.full_lanes_ahead ? ' · downstream capacity limit' : ''}
            </p>
            {junction.forecast_lanes_used > 0 && <p className="mt-1 text-xs font-medium text-teal-800">Forecast used on {junction.forecast_lanes_used} lane(s)</p>}
          </article>
        ))}
      </div>
    </section>
  );
}

export default function SixJunctionResearchPage() {
  const { status, options, connected } = useStudyConnection();
  const [seed, setSeed] = useState(9101);
  const [controller, setController] = useState('gated_pressure');
  const [baseline, setBaseline] = useState('max_pressure');
  const [scenario, setScenario] = useState('surge');
  const [error, setError] = useState('');
  const [pending, setPending] = useState(false);
  const [replays, setReplays] = useState<Replay[]>([]);
  const [track, setTrack] = useState(0);
  const [step, setStep] = useState(0);
  const replayFrame = replays[track]?.frames[step];
  const frame = replayFrame ?? status?.latest;
  const running = status?.status === 'running' || status?.status === 'starting';
  const available = options?.controllers ?? ['gated_pressure', 'max_pressure'];
  const replaySeries = replays[track]?.frames.map((record, index, records) => {
    const previous = records[index - 2];
    return {
      second: record.time_sec,
      measured: record.junctions.reduce((sum, junction) => sum + junction.measured_queue, 0),
      forecast: previous?.junctions.every((junction) => junction.forecast_queue !== null)
        ? previous.junctions.reduce((sum, junction) => sum + (junction.forecast_queue ?? 0), 0) : null,
    };
  });

  async function action(path: string, body?: Record<string, string | number>) {
    setPending(true);
    setError('');
    try {
      const response = await fetch(`${service}/api/research/${path}`, {
        method: 'POST',
        ...(body ? { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {}),
      });
      if (!response.ok) {
        const failure = await response.json();
        throw new Error(typeof failure.detail === 'string' ? failure.detail : 'Check the scenario and seed.');
      }
      if (path === 'start') setReplays([]);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not reach the simulation');
    } finally {
      setPending(false);
    }
  }

  async function readReplay() {
    setError('');
    try {
      const response = await fetch(`${service}/api/research/replay`);
      if (!response.ok) throw new Error('Could not load the recorded decisions.');
      const payload = await response.json();
      setReplays(payload.runs);
      setTrack(0);
      setStep(0);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not load replay');
    }
  }

  return (
    <div className="space-y-5">
      <header className="rounded-2xl bg-slate-950 p-6 text-white sm:p-8">
        <div className="flex flex-wrap justify-between gap-5">
          <div>
            <div className="mb-3 flex items-center gap-2 text-sm text-teal-200"><Network size={17} /> SUMO research twin</div>
            <h2 className="text-3xl font-semibold tracking-tight">Six-junction control lab</h2>
            <p className="mt-2 max-w-xl text-sm text-slate-300">Run the same traffic scenario under two controllers and replay every signal decision.</p>
          </div>
          <span className={`h-fit rounded-full px-3 py-1.5 text-xs ${connected ? 'bg-teal-900 text-teal-100' : 'bg-slate-800 text-slate-200'}`}>
            {connected ? 'SUMO bridge connected' : 'Waiting for simulation bridge'}
          </span>
        </div>
      </header>

      <section aria-label="Scenario configuration" className="rounded-2xl border border-slate-200 bg-white p-5">
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <label className="grid gap-1 text-sm font-medium">Scenario<select value={scenario} onChange={(e) => setScenario(e.target.value)} className={control}>{SCENARIOS.map(([key, label]) => <option key={key} value={key}>{label}</option>)}</select></label>
          <label className="grid gap-1 text-sm font-medium">Traffic seed<input required type="number" min={1} max={2147483647} value={seed || ''} onChange={(e) => setSeed(Number(e.target.value))} className={control} /></label>
          <label className="grid gap-1 text-sm font-medium">Controller<select value={controller} onChange={(e) => setController(e.target.value)} className={control}>{available.map((mode) => <option key={mode} value={mode}>{LABELS[mode]}</option>)}</select></label>
          <label className="grid gap-1 text-sm font-medium">Comparison baseline<select value={baseline} onChange={(e) => setBaseline(e.target.value)} className={control}>{available.map((mode) => <option key={mode} value={mode}>{LABELS[mode]}</option>)}</select></label>
        </div>
        <div className="mt-4 flex flex-wrap gap-2">
          <button disabled={!connected || running || pending || !seed} onClick={() => action('start', { controller, scenario, seed })} className="inline-flex items-center gap-2 rounded-lg bg-teal-700 px-4 py-2.5 text-sm font-medium text-white disabled:opacity-50"><Play size={16} /> Start simulation</button>
          <button disabled={!connected || running || pending || !seed || baseline === controller} onClick={() => action('start', { controller, baseline, scenario, seed })} className="inline-flex items-center gap-2 rounded-lg border border-slate-300 px-4 py-2.5 text-sm font-medium disabled:opacity-50"><GitCompare size={16} /> Run matched comparison</button>
          {running && <button disabled={pending} onClick={() => action('stop')} className="inline-flex items-center gap-2 rounded-lg border border-slate-300 px-4 py-2.5 text-sm font-medium"><Square size={15} /> Stop</button>}
        </div>
        {options && !options.forecast_available && <p className="mt-3 text-sm text-slate-600">Forecast weights are unavailable. Predictive controllers use measured queues.</p>}
        {!connected && <p className="mt-3 text-sm text-slate-600">Start the NexusTwin research service on port 8001.</p>}
        {(error || status?.error) && <p role="alert" className="mt-3 text-sm text-red-700">{error || status?.error}</p>}
      </section>

      {frame && <>
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-sm text-slate-700">
          <span className="inline-flex items-center gap-2 font-semibold text-slate-900"><Activity size={17} className="text-teal-700" /> {replayFrame ? 'Recorded SUMO replay' : running ? 'Live SUMO' : 'Last SUMO frame'}</span>
          <span>{LABELS[frame.controller]}</span><span>Seed {frame.seed}</span><span>{frame.time_sec} s</span>
          {frame.forecast_gate && <span className="capitalize">{frame.forecast_gate}</span>}
          {frame.incident_lane && <span>Restricted lane {frame.incident_lane}</span>}
        </div>
        <JunctionNetwork frame={frame} />
        <p className="break-all text-xs text-slate-500">
          {frame.forecast_checkpoint ? `Forecast checkpoint ${frame.forecast_checkpoint.slice(0, 12)}` : 'Measured queues only'}
          {frame.controller_checkpoint && ` · Policy checkpoint ${frame.controller_checkpoint.slice(0, 12)}`}
        </p>
      </>}

      {Boolean(status?.completed.length) && (
        <section aria-label="Comparison and replay" className="overflow-hidden rounded-2xl border border-slate-200 bg-white p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
            <h3 className="text-lg font-semibold">Run comparison</h3>
            <div className="flex gap-2 text-sm">
              <button onClick={readReplay} className="rounded-lg border border-slate-300 px-3 py-2">Replay decisions</button>
              <a href={`${service}/api/research/export`} className="inline-flex items-center gap-2 rounded-lg border border-slate-300 px-3 py-2"><Download size={16} /> Export CSV</a>
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full whitespace-nowrap text-left text-sm">
              <thead className="border-b text-slate-600"><tr>{['Controller', 'Travel time', 'Waiting time', 'Mean queue', 'Completed', 'Unfinished and queued', 'Fuel', 'CO₂', 'Lane-seconds at capacity'].map((name) => <th key={name} className="p-2 font-medium" scope="col">{name}</th>)}</tr></thead>
              <tbody>{status?.completed.map((item) => <tr key={item.controller} className="border-b last:border-0">
                <th className="p-2 font-medium" scope="row">{LABELS[item.controller]}{!item.full_duration && ' (stopped early)'}</th>
                <td className="p-2">{value(item.completed_travel_sec, ' s')}</td><td className="p-2">{value(item.completed_wait_sec, ' s')}</td>
                <td className="p-2">{value(item.mean_queue)}</td><td className="p-2">{item.finished}</td>
                <td className="p-2">{item.departed_unfinished + item.waiting_to_enter}</td>
                <td className="p-2">{value(item.fuel_kg, ' kg')}</td><td className="p-2">{value(item.co2_kg, ' kg')}</td>
                <td className="p-2">{item.receiving_lane_seconds_at_capacity ?? '—'}</td>
              </tr>)}</tbody>
            </table>
          </div>
          {replays.length > 0 && <div className="mt-4 grid gap-3 sm:grid-cols-2">
            <label className="grid gap-1 text-sm">Recorded controller<select value={track} onChange={(e) => { setTrack(Number(e.target.value)); setStep(0); }} className={control}>{replays.map((run, i) => <option key={run.metrics.controller} value={i}>{LABELS[run.metrics.controller]}</option>)}</select></label>
            <label className="grid gap-1 text-sm">Replay time · {replayFrame?.time_sec ?? 0} s<input aria-label="Replay time" type="range" min={0} max={replays[track].frames.length - 1} value={step} onChange={(e) => setStep(Number(e.target.value))} /></label>
          </div>}
          {replaySeries && <div className="mt-5">
            <h4 className="mb-2 text-sm font-semibold text-slate-800">Network queue by target time</h4>
            <div className="h-52" aria-label="Measured and forecast queue over the replay">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={replaySeries}>
                  <CartesianGrid stroke="#e2e8f0" strokeDasharray="4 4" />
                  <XAxis dataKey="second" unit=" s" tick={{ fontSize: 11 }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                  <Tooltip labelFormatter={(n) => `${n} s`} />
                  <Line type="linear" dataKey="measured" name="Measured vehicles" stroke="#0f766e" strokeWidth={2} dot={false} />
                  <Line type="linear" dataKey="forecast" name="Forecast vehicles" stroke="#7c3aed" strokeDasharray="4 4" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>}
        </section>
      )}
    </div>
  );
}
