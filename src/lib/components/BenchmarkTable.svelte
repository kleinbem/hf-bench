<script lang="ts">
	import type { BenchmarkRecord } from '#lib/pareto';

	let { records }: { records: BenchmarkRecord[] } = $props();
</script>

<section class="surface-card space-y-4 p-5 sm:p-6" aria-labelledby="table-caption">
	<div
		role="region"
		aria-labelledby="table-caption"
		class="bench-table-wrapper rounded-lg border border-line"
	>
		<table class="bench-table text-left text-xs">
			<caption id="table-caption" class="px-4 py-3 text-left text-base font-semibold text-heading">
				3. Complete Quantization, KL-Divergence &amp; Hardware Telemetry Matrix
			</caption>
			<thead>
				<tr class="border-b border-line text-[11px] uppercase text-muted">
					<th class="px-3.5 py-2.5">Model / Quant</th>
					<th class="px-3.5 py-2.5">Hardware</th>
					<th class="px-3.5 py-2.5 text-right">BPW</th>
					<th class="px-3.5 py-2.5 text-right">Size</th>
					<th class="px-3.5 py-2.5 text-right">Mean KLD</th>
					<th class="px-3.5 py-2.5 text-right">Top-1 Match</th>
					<th class="px-3.5 py-2.5 text-right">PPL</th>
					<th class="px-3.5 py-2.5 text-right">Prefill pp512</th>
					<th class="px-3.5 py-2.5 text-right">Decode tg128</th>
					<th class="px-3.5 py-2.5 text-right">Power / J·tok⁻¹</th>
				</tr>
			</thead>
			<tbody class="divide-y divide-line">
				{#each records as row (row.record_id)}
					<tr class="hover:bg-surface-high/60">
						<th scope="row" class="px-3.5 py-2.5 font-mono font-medium whitespace-nowrap">
							{row.model_name} · {row.quant}
						</th>
						<td data-label="Hardware" class="px-3.5 py-2.5 whitespace-nowrap">
							{row.hardware_id}
						</td>
						<td data-label="BPW" class="px-3.5 py-2.5 text-right font-mono">
							{row.bpw.toFixed(2)}
						</td>
						<td data-label="Size" class="px-3.5 py-2.5 text-right font-mono whitespace-nowrap">
							{row.weight_gib.toFixed(2)} GiB
						</td>
						<td data-label="Mean KLD" class="px-3.5 py-2.5 text-right font-mono">
							{row.mean_kld !== null ? row.mean_kld.toFixed(5) : '—'}
						</td>
						<td data-label="Top-1 Match" class="px-3.5 py-2.5 text-right font-mono">
							{row.same_top1_pct !== null ? `${row.same_top1_pct.toFixed(2)}%` : '—'}
						</td>
						<td data-label="PPL" class="px-3.5 py-2.5 text-right font-mono">
							{row.ppl !== null ? row.ppl.toFixed(3) : '—'}
						</td>
						<td
							data-label="Prefill pp512"
							class="px-3.5 py-2.5 text-right font-mono whitespace-nowrap"
						>
							{row.status === 'oom'
								? 'OOM'
								: row.pp512_tok_s !== null
									? `${row.pp512_tok_s.toFixed(1)} tok/s`
									: '—'}
						</td>
						<td
							data-label="Decode tg128"
							class="px-3.5 py-2.5 text-right font-mono whitespace-nowrap"
						>
							{row.status === 'oom'
								? 'OOM (>8 GiB)'
								: row.tg128_tok_s !== null
									? `${row.tg128_tok_s.toFixed(2)} tok/s`
									: '—'}
						</td>
						<td
							data-label="Power / Energy"
							class="px-3.5 py-2.5 text-right font-mono whitespace-nowrap"
						>
							{#if row.avg_watts !== null && row.joules_per_token !== null}
								{row.avg_watts.toFixed(1)} W ({row.joules_per_token.toFixed(3)} J)
							{:else}
								—
							{/if}
						</td>
					</tr>
				{/each}
			</tbody>
		</table>
	</div>
</section>
