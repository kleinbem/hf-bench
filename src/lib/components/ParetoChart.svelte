<script lang="ts">
	import {
		getMetricX,
		getMetricY,
		type BenchmarkRecord,
		type ModelArchitecture,
		type XMetric,
		type YMetric
	} from '#lib/pareto';

	let {
		records,
		models,
		hardwareOptions,
		paretoIds,
		selectedHardware = $bindable('orin-nano'),
		selectedModel = $bindable('all'),
		xMetric = $bindable<XMetric>('mean_kld'),
		yMetric = $bindable<YMetric>('tg128_tok_s')
	}: {
		records: BenchmarkRecord[];
		models: ModelArchitecture[];
		hardwareOptions: { id: string; label: string }[];
		paretoIds: Set<string>;
		selectedHardware?: string;
		selectedModel?: string;
		xMetric?: XMetric;
		yMetric?: YMetric;
	} = $props();

	let selectedPointId = $state<string | null>(null);

	const CHART_W = 760;
	const CHART_H = 340;
	const PAD_L = 64;
	const PAD_R = 28;
	const PAD_T = 24;
	const PAD_B = 46;

	const xLabels: Record<XMetric, string> = {
		mean_kld: 'Mean KL-Divergence vs FP16 (nats — lower is higher quality)',
		weight_gib: 'Quantized Model Size (GiB — lower fits smaller edge RAM)',
		joules_per_token: 'Energy per Generated Token (Joules/tok — lower is greener)'
	};

	let plotted = $derived.by(() => {
		const valid = records
			.map((rec) => ({
				rec,
				x: getMetricX(rec, xMetric),
				y: getMetricY(rec, yMetric)
			}))
			.filter(
				(d): d is { rec: BenchmarkRecord; x: number; y: number } =>
					d.rec.status === 'ok' && d.x !== null && d.y !== null
			);

		if (valid.length === 0) {
			return { points: [], linePath: '', xMin: 0, xMax: 1, yMin: 0, yMax: 1 };
		}

		const xs = valid.map((d) => d.x);
		const ys = valid.map((d) => d.y);
		const rawXMin = Math.min(...xs);
		const rawXMax = Math.max(...xs);
		const rawYMin = Math.min(...ys);
		const rawYMax = Math.max(...ys);

		const xSpan = Math.max(1e-6, rawXMax - rawXMin);
		const ySpan = Math.max(1e-6, rawYMax - rawYMin);
		const xMin = Math.max(0, rawXMin - xSpan * 0.08);
		const xMax = rawXMax + xSpan * 0.08;
		const yMin = Math.max(0, rawYMin - ySpan * 0.12);
		const yMax = rawYMax + ySpan * 0.12;

		const innerW = CHART_W - PAD_L - PAD_R;
		const innerH = CHART_H - PAD_T - PAD_B;

		const toSvgX = (v: number) => PAD_L + ((v - xMin) / (xMax - xMin)) * innerW;
		const toSvgY = (v: number) => PAD_T + innerH - ((v - yMin) / (yMax - yMin)) * innerH;

		const points = valid.map((d) => ({
			...d,
			cx: toSvgX(d.x),
			cy: toSvgY(d.y),
			isPareto: paretoIds.has(d.rec.record_id)
		}));

		const frontierPts = points.filter((p) => p.isPareto).sort((a, b) => a.x - b.x);
		const linePath = frontierPts
			.map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p.cx.toFixed(1)} ${p.cy.toFixed(1)}`)
			.join(' ');

		return { points, linePath, xMin, xMax, yMin, yMax };
	});

	let oomRecords = $derived(records.filter((r) => r.status === 'oom'));

	let activePoint = $derived.by(() => {
		if (!selectedPointId) return plotted.points[0] ?? null;
		return (
			plotted.points.find((p) => p.rec.record_id === selectedPointId) ?? plotted.points[0] ?? null
		);
	});
</script>

<section class="surface-card space-y-5 p-5 sm:p-6" aria-labelledby="pareto-heading">
	<div class="flex flex-wrap items-end justify-between gap-4">
		<div>
			<h2 id="pareto-heading" class="text-lg font-semibold text-heading">
				1. Quality vs. Speed &amp; Energy Pareto Frontier
			</h2>
			<p class="text-xs text-muted">
				Connected accent curve highlights non-dominated Pareto-optimal quantizations. Compare
				<code>Q4_K_M</code> (agentic <code>imatrix</code>) against <code>Q4_K_M-std</code> (uncalibrated).
			</p>
		</div>
		<div class="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
			<label class="space-y-1 text-xs">
				<span class="text-muted">Hardware</span>
				<select
					bind:value={selectedHardware}
					class="w-full rounded-md border border-line bg-surface px-2.5 py-1.5 text-xs text-fg"
				>
					<option value="all">All Hardware</option>
					{#each hardwareOptions as hw (hw.id)}
						<option value={hw.id}>{hw.id}</option>
					{/each}
				</select>
			</label>
			<label class="space-y-1 text-xs">
				<span class="text-muted">Model</span>
				<select
					bind:value={selectedModel}
					class="w-full rounded-md border border-line bg-surface px-2.5 py-1.5 text-xs text-fg"
				>
					<option value="all">All Models</option>
					{#each models as m (m.slug)}
						<option value={m.slug}>{m.display_name}</option>
					{/each}
				</select>
			</label>
			<label class="space-y-1 text-xs">
				<span class="text-muted">X-Axis (Cost/Loss)</span>
				<select
					bind:value={xMetric}
					class="w-full rounded-md border border-line bg-surface px-2.5 py-1.5 text-xs text-fg"
				>
					<option value="mean_kld">Mean KLD (nats)</option>
					<option value="weight_gib">Size (GiB)</option>
					<option value="joules_per_token">Joules / token</option>
				</select>
			</label>
			<label class="space-y-1 text-xs">
				<span class="text-muted">Y-Axis (Throughput)</span>
				<select
					bind:value={yMetric}
					class="w-full rounded-md border border-line bg-surface px-2.5 py-1.5 text-xs text-fg"
				>
					<option value="tg128_tok_s">Decode tg128 (tok/s)</option>
					<option value="pp512_tok_s">Prefill pp512 (tok/s)</option>
				</select>
			</label>
		</div>
	</div>

	<div class="grid gap-5 lg:grid-cols-[1fr_280px]">
		<div class="overflow-x-auto rounded-lg border border-line p-2">
			{#if plotted.points.length === 0}
				<div class="flex h-64 items-center justify-center text-xs text-muted">
					No non-OOM measurements have {xMetric} available for this hardware selection. Try Mean
					KLD or Size (GiB).
				</div>
			{:else}
				<svg
					viewBox="0 0 {CHART_W} {CHART_H}"
					class="h-auto w-full min-w-[520px]"
					role="img"
					aria-label="Scatter plot of quantization quality or size versus inference throughput"
				>
					<line
						x1={PAD_L}
						y1={CHART_H - PAD_B}
						x2={CHART_W - PAD_R}
						y2={CHART_H - PAD_B}
						stroke="currentColor"
						stroke-opacity="0.25"
					/>
					<line
						x1={PAD_L}
						y1={PAD_T}
						x2={PAD_L}
						y2={CHART_H - PAD_B}
						stroke="currentColor"
						stroke-opacity="0.25"
					/>

					<text x={PAD_L} y={CHART_H - 12} font-size="11" fill="currentColor" opacity="0.75">
						{plotted.xMin.toFixed(xMetric === 'mean_kld' ? 4 : 2)}
					</text>
					<text
						x={CHART_W - PAD_R}
						y={CHART_H - 12}
						text-anchor="end"
						font-size="11"
						fill="currentColor"
						opacity="0.75"
					>
						{plotted.xMax.toFixed(xMetric === 'mean_kld' ? 4 : 2)}
					</text>
					<text
						x={CHART_W / 2}
						y={CHART_H - 10}
						text-anchor="middle"
						font-size="11"
						fill="currentColor"
						opacity="0.85"
					>
						{xLabels[xMetric]}
					</text>
					<text
						x={PAD_L - 8}
						y={PAD_T + 10}
						text-anchor="end"
						font-size="11"
						fill="currentColor"
						opacity="0.75"
					>
						{plotted.yMax.toFixed(1)}
					</text>
					<text
						x={PAD_L - 8}
						y={CHART_H - PAD_B}
						text-anchor="end"
						font-size="11"
						fill="currentColor"
						opacity="0.75"
					>
						{plotted.yMin.toFixed(1)}
					</text>

					{#if plotted.linePath}
						<path
							d={plotted.linePath}
							fill="none"
							stroke="var(--color-accent)"
							stroke-width="2.25"
							stroke-dasharray="5 3"
						/>
					{/if}

					{#each plotted.points as pt (pt.rec.record_id)}
						<g
							class="cursor-pointer"
							role="button"
							tabindex="0"
							aria-label="{pt.rec.model_name} {pt.rec.quant}: {pt.y} tok/s"
							onclick={() => {
								selectedPointId = pt.rec.record_id;
							}}
							onkeydown={(e) => {
								if (e.key === 'Enter' || e.key === ' ') {
									e.preventDefault();
									selectedPointId = pt.rec.record_id;
								}
							}}
						>
							<circle
								cx={pt.cx}
								cy={pt.cy}
								r={pt.isPareto ? 7 : 5.5}
								fill={pt.rec.imatrix_used ? (pt.isPareto ? '#38bdf8' : '#818cf8') : '#f59e0b'}
								stroke="currentColor"
								stroke-width={activePoint?.rec.record_id === pt.rec.record_id ? 2.5 : 1}
							/>
							<text x={pt.cx + 9} y={pt.cy + 4} font-size="11" fill="currentColor" opacity="0.9">
								{pt.rec.quant}
							</text>
						</g>
					{/each}
				</svg>
			{/if}
		</div>

		<div class="space-y-4">
			{#if activePoint}
				{const r = $derived(activePoint.rec)}
				<div class="rounded-lg border border-line p-4 text-xs space-y-2">
					<div class="flex items-center justify-between gap-2">
						<span class="font-semibold text-sm text-heading">{r.model_name} · {r.quant}</span>
						{#if activePoint.isPareto}
							<span class="rounded bg-accent-soft px-2 py-0.5 text-[11px] text-accent-soft-fg">
								Pareto Optimal
							</span>
						{/if}
					</div>
					<div class="text-muted">{r.hardware_label}</div>
					<dl class="grid grid-cols-2 gap-y-1.5 pt-2 border-t border-line">
						<dt class="text-muted">Weights / BPW</dt>
						<dd class="text-right font-mono">{r.weight_gib.toFixed(2)} GiB ({r.bpw} bpw)</dd>
						<dt class="text-muted">Decode tg128</dt>
						<dd class="text-right font-mono">{r.tg128_tok_s?.toFixed(2) ?? '—'} tok/s</dd>
						<dt class="text-muted">Prefill pp512</dt>
						<dd class="text-right font-mono">{r.pp512_tok_s?.toFixed(1) ?? '—'} tok/s</dd>
						<dt class="text-muted">Mean KLD</dt>
						<dd class="text-right font-mono">{r.mean_kld?.toFixed(5) ?? '—'} nats</dd>
						<dt class="text-muted">Top-1 Agreement</dt>
						<dd class="text-right font-mono">
							{r.same_top1_pct !== null ? `${r.same_top1_pct.toFixed(2)}%` : '—'}
						</dd>
						<dt class="text-muted">Energy / Token</dt>
						<dd class="text-right font-mono">
							{r.joules_per_token !== null ? `${r.joules_per_token.toFixed(3)} J` : '—'}
						</dd>
					</dl>
				</div>
			{/if}

			{#if oomRecords.length > 0}
				<div
					class="rounded-lg border border-status-danger-border bg-status-danger-soft p-3.5 text-xs space-y-1.5"
				>
					<div class="font-semibold text-status-danger">
						8 GiB Edge Unified-Memory Cliff ({oomRecords.length} OOM)
					</div>
					{#each oomRecords as oom (oom.record_id)}
						<div>
							<span class="font-mono font-medium">{oom.model_name} {oom.quant}</span>
							({oom.weight_gib.toFixed(2)} GiB) — exceeds {oom.memory_budget_gib} GiB unified budget.
						</div>
					{/each}
				</div>
			{/if}
		</div>
	</div>
</section>
