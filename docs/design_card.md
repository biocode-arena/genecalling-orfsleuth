# Design card: orfsleuth (genecalling)

> Algorithmic similarity and reference-relative distinctiveness only. Scores depend on the ontology version and the named reference library; they are not percentages, not evidence of code copying or of access to source code, and an unexplained component is not evidence of novelty. draft ontology, not reviewed by a domain expert

## Resemblance (method level)

| Reference | S at method level | Share of components explained alone |
|---|---|---|
| pyrodigal-gv | 0.000 | 0.000 |
| metagenemark2 | 0.455 | 0.467 |
| pyrodigal-meta | 0.607 | 0.633 |
| pyrodigal | 0.701 | 0.933 |
| fraggenescan | 0.282 | 0.267 |
| prodigal | 0.650 | 0.833 |
| phanotate | 0.349 | 0.367 |
| glimmer3 | 0.497 | 0.433 |
| balrog | 0.392 | 0.433 |

pyrodigal explains the largest share of this tool's components alone (0.933).

## Outside the library

RUS is 0.067: the slot-weighted share of this tool's components whose method no reference tool uses.

Counting the 4 unmapped items as explained gives RUS 0.056; counting them as unexplained gives 0.347.

The reference tools score 0.000 to 0.500 against each other; this tool is within that range. Leave-one-out RUS of each reference, scored against the other references: pyrodigal-gv 0.000, metagenemark2 0.056, pyrodigal-meta 0.000, pyrodigal 0.000, fraggenescan 0.000, prodigal 0.000, phanotate 0.333, glimmer3 0.250, balrog 0.500. Each reference is scored against the other 8 references and this tool against all 9, so the two numbers are not on equal terms.

By prior-art tier: published_in_field 0.067, related_in_field 0.000, textbook 0.000, none_recorded 0.000. The tier none_recorded means that the prior-art file records no earlier use; it is not evidence that none exists.

Components that no reference tool explains:

| Slot | Concept | Prior-art tier | Basis | Evidence |
|---|---|---|---|---|
| gene_selection | `gene_selection/local_selection/greedy_overlap_resolution/length_score_rules` | published_in_field | Glimmer2 resolves overlaps with rules on ORF lengths, scores and the IMM score of the overlap (as quoted in the Glimmer3 paper), and Orphelia selects genes greedily with a maximal overlap of 60 bp. | genecaller.py:721-725; genecaller.py:738-742; genecaller.py:751-751; genecaller.py:953-953; genecaller.py:738-751 |

## Not measured

Design choices with no ontology term. They are in neither the numerator nor the denominator of RUS:

| Slot | Description | Reason |
|---|---|---|
| model_training | Bootstrap coding parameters from long internal boundary-to-boundary ORFs chosen in decreasing length while allowing up to one quarter of each region to be already occupied. | No method fits literally: long_orf_training_set requires non-overlapping training ORFs, whereas the executed occupancy rule permits overlapping regions. Length and overlap are the only seed-selection criteria, but length_only cannot override the parent method's non-overlap requirement; using unlisted would not repair that method-level mismatch. |
| model_training | Create input-trained coding mixture components by length-weighted clustering of individual genes' square-root codon frequencies, then refit components from winning gene assignments while sharing the start model. | No family/method combination describes gene-level compositional mixture training. The nearest method, cluster_then_retrain, requires fragments grouped by likely source organism; the extraction establishes clustering of genes by codon usage, not fragment or organism assignment. Iterative re-estimation is mapped separately and does not supply a node for this mixture construction. |
| model_training | Choose a coding component independently for each candidate by maximizing its dicodon sum plus the log of the component's learned mixture weight. | No model-choice method fits this candidate-specific latent-component assignment. best_score_selection keeps one model per input sequence by total sequence score; here candidates on the same contig can choose different components, with no contig-level model choice. GC-content and taxonomic selection are also unsupported. The choice is assigned to model_training because that slot explicitly covers parameter-set selection. |
| genetic_code_and_errors | Infer one global stop-codon set by independently testing TAG and TGA for relative in-frame density and masked downstream coding continuation in TAA-delimited regions, retaining TAA throughout. | The translation_table_choice family fits, but no method does: declared_translation_table forbids inference, score_selected_table compares models for multiple tables, and block_wise_recoding_detection identifies different recoding regions within a sequence. This probe removes stops globally using local coding-continuation evidence from one preliminary model, without table-model competition or block-specific codes. |

Slots in which the mapping found no component: genetic_code_and_errors, auxiliary_evidence.

This card does not measure the effect of any component on benchmark results.

## Provenance

- Extractor: gpt-6-astra, prompt version extraction_v2, 132 anchors checked against the source.
- Mapper: gpt-6-astra, prompt version mapping_v2.
- Ontology: ontology_v1.yaml, version 1, sha256 2992184645c8.
- Reference library: genecalling_sota_v1 (pyrodigal-gv, metagenemark2, pyrodigal-meta, pyrodigal, fraggenescan, prodigal, phanotate, glimmer3, balrog).
- Prior-art file: prior_art_v1.yaml, version 1, status draft.
