<script lang="ts">
	import {
		computeEdgeMemory,
		uniqueQuantsForModel,
		type BenchmarkRecord,
		type ModelArchitecture
	} from '#lib/pareto';

	let {
		records,
		models,
		sizerModelSlug = $bindable('qwen3-4b'),
		budgetGib = $bindable(7.6),
		contextTokens = $bindable(8192),
		kvBits = $bindable<16 | 8 | 4>(16)
	}: {
		records: BenchmarkRecord[];
		models: ModelArchitecture[];
		sizerModelSlug?: string;
		budgetGib?: number;
		contextTokens?: number;
		kvBits?: 16 | 8 | 4;
	} = $props();

	let activeSizerArch = $derived(models.find((m) => m.slug === sizerModelSlug) ?? models[0] ?? null);

	let sizerRows = $derived.by(() => {
		if (!activeSizerArch) return [];
		const isCuda = budgetGib <= 10;
		return uniqueQuantsForModel(records, activeSizerArch.slug).map((rec) => ({
			rec,
			mem: computeEdgeMemory(
				activeSizerArch,
				rec.weight_gib,
				contextTokens,
				kvBits,
				budgetGib,
				isCuda
			)
		}));
	});
</script>

{#snippet metricBadge(fitState: 'comfortable' | 'tight' | 'oom')}
	{#if fitState === 'comfortable'}
		<span
			class="rounded-full bg-status-success-soft px-2.5 py-0.5 text-xs font-medium text-status-success"
		>
			Fits Edge RAM
		</span>
	{:else if fitState === 'tight'}
		<span
			class="rounded-full bg-status-warning-soft px-2.5 py-0.5 text-xs font-medium text-status-warning"
		>
			Tight (&lt;550 MiB)
		</span>
	{:else}
		<span
			class="rounded-full bg-status-danger-soft px-2.5 py-0.5 text-xs font-medium text-status-danger"
		>
			OOM Cliff
		</span>
	{/if}
{/snippet}

<section class="surface-card space-y-5 p-5 sm:p-6" aria-labelledby="sizer-heading">
	<div class="flex flex-wrap items-center justify-between gap-3">
		<div>
			<h2 id="sizer-heading" class="text-lg font-semibold text-heading">
				2. Edge Unified-Memory &amp; GQA KV-Cache Sizer
			</h2>
			<p class="text-xs text-muted">
				Exact memory budget planner accounting for model weights, Grouped-Query Attention KV cache,
				and Tegra Linux + CUDA context overhead.
			</p>
		</div>
		<div class="flex flex-wrap gap-2 text-xs">
			<button
				type="button"
				onclick={() => {
					budgetGib = 7.6;
				}}
				class={[
					'rounded-md border px-2.5 py-1 font-medium cursor-pointer',
					budgetGib === 7.6
						? 'border-accent bg-accent-soft text-accent-soft-fg'
						: 'border-line text-muted hover:text-fg'
				]}
			>
				Jetson Orin Nano (7.6 GiB usable)
			</button>
			<button
				type="button"
				onclick={() => {
					budgetGib = 16;
				}}
				class={[
					'rounded-md border px-2.5 py-1 font-medium cursor-pointer',
					budgetGib === 16
						? 'border-accent bg-accent-soft text-accent-soft-fg'
						: 'border-line text-muted hover:text-fg'
				]}
			>
				16 GiB Edge Node
			</button>
			<button
				type="button"
				onclick={() => {
					budgetGib = 62;
				}}
				class={[
					'rounded-md border px-2.5 py-1 font-medium cursor-pointer',
					budgetGib === 62
						? 'border-accent bg-accent-soft text-accent-soft-fg'
						: 'border-line text-muted hover:text-fg'
				]}
			>
				nixos-nvme (62 GiB)
			</button>
		</div>
	</div>

	<div class="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
		<label class="space-y-1.5 text-xs">
			<span class="font-medium">Architecture</span>
			<select
				bind:value={sizerModelSlug}
				class="w-full rounded-md border border-line bg-surface px-2.5 py-2 text-xs text-fg"
			>
				{#each models as m (m.slug)}
					<option value={m.slug}>{m.display_name} ({m.num_layers}L / {m.num_kv_heads} KV)</option>
				{/each}
			</select>
		</label>

		<div class="space-y-1 text-xs">
			<label for="budget-slider" class="flex justify-between font-medium">
				<span>RAM / VRAM Budget</span>
				<span class="font-mono">{budgetGib.toFixed(1)} GiB</span>
			</label>
			<input
				id="budget-slider"
				type="range"
				class="edge-slider"
				min="4"
				max="64"
				step="0.2"
				bind:value={budgetGib}
				aria-valuetext="{budgetGib.toFixed(1)} GiB"
				style:--attr-min={4}
				style:--attr-max={64}
				style:--control-value={budgetGib}
			/>
		</div>

		<div class="space-y-1 text-xs">
			<label for="ctx-slider" class="flex justify-between font-medium">
				<span>Context Window</span>
				<span class="font-mono">{contextTokens.toLocaleString()} tok</span>
			</label>
			<input
				id="ctx-slider"
				type="range"
				class="edge-slider"
				min="1024"
				max="32768"
				step="1024"
				bind:value={contextTokens}
				aria-valuetext="{contextTokens} tokens"
				style:--attr-min={1024}
				style:--attr-max={32768}
				style:--control-value={contextTokens}
			/>
		</div>

		<label class="space-y-1.5 text-xs">
			<span class="font-medium">KV-Cache Precision (<code>-ctk/-ctv</code>)</span>
			<select
				bind:value={kvBits}
				class="w-full rounded-md border border-line bg-surface px-2.5 py-2 text-xs text-fg"
			>
				<option value={16}>FP16 (16-bit default)</option>
				<option value={8}>Q8_0 (8-bit KV cache)</option>
				<option value={4}>Q4_0 (4-bit KV cache)</option>
			</select>
		</label>
	</div>

	<div class="space-y-2.5">
		{#each sizerRows as row (row.rec.quant)}
			{const wPct = $derived(Math.min(100, (row.mem.weightsGib / budgetGib) * 100))}
			{const kvPct = $derived(Math.min(100 - wPct, (row.mem.kvCacheGib / budgetGib) * 100))}
			{const sysPct = $derived(Math.min(
				100 - wPct - kvPct,
				(row.mem.runtimeOverheadGib / budgetGib) * 100
			))}
			<div class="rounded-lg border border-line p-3 text-xs space-y-2">
				<div class="flex flex-wrap items-center justify-between gap-2">
					<div class="flex items-center gap-2.5">
						<span class="font-mono font-semibold text-sm text-heading">{row.rec.quant}</span>
						<span class="text-muted">
							Weights {row.mem.weightsGib.toFixed(2)} GiB + KV {row.mem.kvCacheGib.toFixed(2)} GiB +
							OS/CUDA {row.mem.runtimeOverheadGib.toFixed(2)} GiB =
							<strong class="text-fg">{row.mem.totalGib.toFixed(2)} GiB</strong>
						</span>
					</div>
					<div class="flex items-center gap-2">
						<span class="font-mono text-muted">
							{row.mem.headroomGib >= 0
								? `+${row.mem.headroomGib.toFixed(2)} GiB free`
								: `${row.mem.headroomGib.toFixed(2)} GiB over`}
						</span>
						{@render metricBadge(row.mem.fitState)}
					</div>
				</div>
				<div class="flex h-2.5 w-full overflow-hidden rounded-full bg-surface-high">
					<div
						class="bg-accent"
						style:width="{wPct}%"
						title="Weights: {row.mem.weightsGib.toFixed(2)} GiB"
					></div>
					<div
						class="bg-status-info"
						style:width="{kvPct}%"
						title="KV Cache: {row.mem.kvCacheGib.toFixed(2)} GiB"
					></div>
					<div
						class="bg-muted"
						style:width="{sysPct}%"
						title="OS + CUDA Context: {row.mem.runtimeOverheadGib.toFixed(2)} GiB"
					></div>
				</div>
			</div>
		{/each}
	</div>
</section>
