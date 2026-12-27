<script lang="ts">
	import ThemeToggle from '@kleinbem/web-config/theme/toggle';
	import BenchmarkTable from '#lib/components/BenchmarkTable.svelte';
	import EdgeSizer from '#lib/components/EdgeSizer.svelte';
	import ParetoChart from '#lib/components/ParetoChart.svelte';
	import {
		computeParetoIds,
		listHardwareOptions,
		type SpaceDataset,
		type XMetric,
		type YMetric
	} from '#lib/pareto';

	let dataset = $state.raw<SpaceDataset | null>(null);
	let loadError = $state<string | null>(null);

	let selectedHardware = $state<string>('orin-nano');
	let selectedModel = $state<string>('all');
	let xMetric = $state<XMetric>('mean_kld');
	let yMetric = $state<YMetric>('tg128_tok_s');

	let budgetGib = $state<number>(7.6);
	let contextTokens = $state<number>(8192);
	let kvBits = $state<16 | 8 | 4>(16);
	let sizerModelSlug = $state<string>('qwen3-4b');

	async function loadTelemetry() {
		try {
			const res = await fetch('./data/benchmarks.json');
			if (!res.ok) {
				throw new Error(`HTTP ${res.status}`);
			}
			const data = (await res.json()) as SpaceDataset;
			dataset = data;
			if (data.models.length > 0 && !data.models.some((m) => m.slug === sizerModelSlug)) {
				sizerModelSlug = data.models[0].slug;
			}
			const hwIds = new Set(data.records.map((r) => r.hardware_id));
			if (!hwIds.has(selectedHardware) && data.records.length > 0) {
				selectedHardware = data.records[0].hardware_id;
			}
		} catch (err) {
			loadError = err instanceof Error ? err.message : String(err);
		}
	}

	const initialFetch = loadTelemetry();

	let hardwareOptions = $derived(dataset ? listHardwareOptions(dataset.records) : []);

	let filteredRecords = $derived.by(() => {
		if (!dataset) return [];
		return dataset.records.filter(
			(r) =>
				(selectedHardware === 'all' || r.hardware_id === selectedHardware) &&
				(selectedModel === 'all' || r.model_slug === selectedModel)
		);
	});

	let paretoIds = $derived(computeParetoIds(filteredRecords, xMetric, yMetric));
</script>

<main class="mx-auto max-w-6xl space-y-8 px-4 py-8 sm:px-6">
	<header class="flex flex-wrap items-start justify-between gap-4 border-b border-line pb-6">
		<div class="space-y-1.5">
			<div class="flex items-center gap-2 text-xs font-semibold tracking-wider uppercase text-muted">
				<span>kleinbem / hf-bench</span>
				<span>•</span>
				<span>llama.cpp imatrix + CUDA sm_87 Telemetry</span>
			</div>
			<h1 class="text-2xl font-bold tracking-tight text-heading sm:text-3xl">
				Edge &amp; Local GGUF Pareto Frontier Explorer
			</h1>
			<p class="max-w-3xl text-sm text-muted">
				Exact FP16 logit Kullback-Leibler divergence (<code>--kl-divergence</code>), decode
				throughput, unified-memory OOM boundaries, and hardware power efficiency across 8 GiB
				NVIDIA Jetson Orin Nano (<code>sm_87</code> CUDA) and x86_64 Raptor Lake.
			</p>
		</div>
		<div class="flex items-center gap-3">
			<a
				href="https://huggingface.co/datasets/kleinbem/edge-llm-benchmarks"
				target="_blank"
				rel="noreferrer"
				class="surface-card px-3 py-1.5 text-xs font-medium hover:opacity-90"
			>
				Parquet Dataset ↗
			</a>
			<a
				href="https://github.com/kleinbem/hf-bench"
				target="_blank"
				rel="noreferrer"
				class="surface-card px-3 py-1.5 text-xs font-medium hover:opacity-90"
			>
				Nix Flake Source ↗
			</a>
			<ThemeToggle />
		</div>
	</header>

	{#await initialFetch}
		<div class="surface-card p-8 text-sm text-muted">Loading benchmark telemetry…</div>
	{:then}
		{#if loadError}
			<div
				role="alert"
				class="surface-card border-status-danger-border p-6 text-sm text-status-danger"
			>
				Failed to load telemetry JSON: {loadError}
			</div>
		{:else if dataset}
			<ParetoChart
				records={filteredRecords}
				models={dataset.models}
				{hardwareOptions}
				{paretoIds}
				bind:selectedHardware
				bind:selectedModel
				bind:xMetric
				bind:yMetric
			/>

			<EdgeSizer
				records={dataset.records}
				models={dataset.models}
				bind:sizerModelSlug
				bind:budgetGib
				bind:contextTokens
				bind:kvBits
			/>

			<BenchmarkTable records={filteredRecords} />
		{/if}
	{/await}
</main>
