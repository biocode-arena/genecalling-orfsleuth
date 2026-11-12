# OrfSleuth 0.1.0 - a self-training prokaryotic / viral CDS finder

`genecaller/run.sh <genome.fna> <out.gff3> <threads>`

Pure Python 3.12 + numpy (no compile step, so there is no `build.sh`).
Everything is learned from the input file itself; no external data, model
or sequence is embedded.

## Algorithm

### 1. Encoding
The FASTA is read into a byte array per contig (`A,C,G,T -> 0..3`,
everything else `4`).  For each contig both strands are encoded; the minus
strand is processed as its own sequence and the coordinates are mapped back
at the end.  From each strand two index arrays are derived:

* `cod[i]` - the codon id (`b0*16+b1*4+b2`, `-1` if the triplet holds an N),
* `hx[i] = cod[i]*64 + cod[i+3]` - the in-frame **dicodon** (6-mer) id.

A frame `f` of a strand is just the slice `i = f, f+3, f+6, ...`, so stop
positions, start positions and prefix sums of the coding score are plain
numpy operations.  All ORF scoring is done with prefix sums, which makes
the score of any candidate gene an O(1) subtraction.

### 2. Coding model
A dicodon log-odds table of 4096 entries:

```
L[c1,c2] = log P_cod(c1)/P_bg(c1) + log P_cod(c2|c1)/P_bg(c2|c1)
```

* `P_cod` is estimated from the current coding set (in-frame codons only),
* `P_bg` from **all** positions of **all three frames of both strands** of
  the whole input.  That background is what makes a frame-shifted or
  reverse-complement "shadow" ORF score near zero while the true frame
  scores positive.
* The conditional terms are backed off to the codon marginal with a
  pseudo-count of 20, so the table degrades gracefully to pure codon usage
  when the training set is small (40 kb phages).

The score of a candidate gene is the sum of `L` over its codons, minus
`LAM = 0.03` per codon (a coding-density prior), minus
`SQPEN * sqrt(codons)` with `SQPEN = 0.8`, plus the start score.  The
square-root term is a length prior: the noise of the summed log-odds grows
with the square root of the length, so a short ORF needs a relatively
higher score than a long one before it is believable.  An ORF cut off by a
contig end is exempt from it, because its true length is unknown and at
least what is visible.  Short predictions are by far the largest class of
false positive (on the synthetic contig set, 166 of 347 false positives
were under 120 nt against only 42 true positives there), and this term
raised the two synthetic contig items from 0.972/0.970 to 0.974/0.978 F1.
For virus-sized inputs `SQPEN` is lowered to 0.3, because phage genes are
short and densely packed.

### 3. Mixture of coding models
Real inputs are not homogeneous: phages carry atypical genes, and the
metagenome-like items mix four genomes of different GC in one file.  After
the first pass the predicted genes are clustered by their codon-frequency
vectors (Hellinger k-means, k-means++ seeding, fixed seed, `K <= 3`,
at least 18 genes per component) and one dicodon table is fitted per
cluster.  A candidate is then scored with the **best** component,
`max_k (coding_k + log w_k)`.  The component that won is remembered and the
mixture is re-fitted from the genes assigned to it (hard EM, 3 rounds).
On the synthetic fragmented test this lifted F1 from 0.960 to 0.973; one
global model does not fit a mixed file.

### 4. Genetic code (stop-codon set)
The code is never given, so the stop set is inferred.  TAA is treated as a
stop always; TGA and TAG are tested independently.

The test rests on one observation: **inside a gene there is no in-frame
TAA**, so if TAA is used as the only stop codon, the long TAA-to-TAA
stretches of a frame are essentially whole genes - and, crucially, they are
*not* broken up by a reassigned TGA or TAG.  So:

1. A coding model is trained the usual way (longest non-overlapping ORFs,
   standard stop set).  Even in a recoded genome that training set consists
   of gene *fragments*, which still give a usable coding model.
2. All ORFs of at least 900 nt are collected with **TAA as the only stop**.
   They are scored with the model, with every dicodon that contains the
   tested codon `x` masked out (a model trained with `x` as a stop has
   never seen those, so including them would throw out exactly the regions
   of interest).  Those above 0.6 of the mean coding score are taken
   longest-first and non-overlapping: the confident coding regions.
3. Inside them two statistics are measured for `x`:
   * `dr` - in-frame density of `x` divided by the frequency of `x` in the
     whole input.  A sense codon occurs in frame at a good fraction of its
     composition frequency; a real stop codon only turns up where a region
     runs across a gene end, an order of magnitude more rarely.  Dividing
     by the background frequency makes the statistic GC-independent, so a
     high-GC genome that uses TGA as its main stop is not mistaken for a
     reassigned code.
   * `fa` - the share of those in-frame occurrences after which the coding
     signal continues (next 14 unmasked codons above 0.3 of the mean coding
     score).  After a real stop comes 3'-UTR or intergenic DNA.
4. `x` is called a sense codon when at least 12 in-frame occurrences and 8
   testable windows were found and `dr * fa >= 0.16`.  Inputs below 25 kb
   are left at the standard code (too little sequence to tell).

Measured evidence `dr*fa` (decision threshold 0.16):

| item | TGA | TAG | truth |
|------|-----|-----|-------|
| i01 bacterium 0.67 Mb   | 0.013 | 0.017 | standard |
| i02 archaeon 0.66 Mb    | 0.020 | 0.017 | standard |
| i03 code 4              | **0.251** | 0.030 | TGA sense |
| i04 phage 40 kb         | 0.014 | 0.018 | standard |
| synthetic 1-30 kb contigs | 0.016 | 0.017 | standard |
| synthetic 300-1500 nt contigs | 0.078 | 0.031 | standard |
| synthetic TAG=Gln, 0.67 Mb | 0.017 | **0.558** | TAG sense |
| synthetic TGA=Gly, 0.66 Mb | **0.634** | 0.018 | TGA sense |
| synthetic TGA=Trp, 40 kb phage | **0.348** | 0.040 | TGA sense |
| synthetic TAG=Gln, 40 kb phage | 0.121 | **0.208** | TAG sense |

The worst case is the last row, a 40 kb phage with 2.4 % of its codons
recoded to TAG - deliberately harsher than the real reassigned-stop phages,
which are 100 kb.  The four synthetic recoded genomes were built by
`makecode.py`, which substitutes a stop codon for a synonymous sense codon
inside the annotated genes of a dev item and moves the genes that ended in
that codon to TAA; they exist because `dev/mini` contains only one recoded
genome (i03, code 4) and no TAG-reassigned one.  Their truth files are the
unchanged dev truth, since substitutions do not move coordinates.  Scores
on them: 0.977 (TAG bacterium), 0.991 (TGA archaeon), 0.904 / 0.882 (the
two recoded phages).

Only the stop set matters for gene finding, not which amino acid is
inserted, so the same mechanism covers genetic code 4 (TGA=Trp), code 25
(TGA=Gly) and the phages in which TAG is reassigned.  Getting i03 right
moves its F1 from 0.46 to 0.97.

An earlier version of this probe looked at the continuation past ORFs that
*end* in `x`; it was replaced because it needed the (badly fragmented)
standard-code ORFs and failed on a heavily recoded phage, and a variant
that trained the model on the permissive ORFs misfired on short contigs.
The in-frame density statistic is what made the test robust in both
regimes.

### 5. Start model
Per ORF, every ATG/GTG/TTG upstream of the stop and downstream of the
previous in-frame stop is a candidate 5' end.  The best one is chosen with
a range-maximum over the prefix sums (`argmax_s startscore(s) - cum(s)`),
so all starts of a contig are evaluated in one vectorised pass.
`startscore` = log-odds of the start-codon type (fitted on the predicted
genes) + a 24-base positional nucleotide log-odds matrix over the upstream
region (also fitted on the predicted genes, background = the mono-
nucleotide composition of the input, symmetrised).  That window covers the
Shine-Dalgarno region and the general AT-rich 5' context.
F1 does not depend on the start, so the start model is deliberately simple;
start accuracy on dev is 0.77-0.90.

Contig ends: if an ORF reaches the contig edge without an upstream stop, an
extra 5'-open candidate starting at the first whole codon of the frame is
added (prior `-2.0`).  Those genes are real hits (`cds5p` in the truth), so
they matter for the short-contig items.  ORFs that run off the 3' end
without a stop cannot be scored by the benchmark; they are kept in the
layout as *blockers* (so they can suppress a shadow ORF on the other
strand) but never written out.

### 6. Gene layout
One best candidate per ORF (the stop uniquely identifies the ORF, and the
benchmark matches on the 3' end, so this is exactly one candidate per
possible true positive).  Candidates with `score <= T0 = 3` are dropped;
the rest go into a maximum-weight chain found by a dynamic program over
the candidates of a contig sorted by right end:

```
dp[i] = w[i] + max( max_{right_j < left_i} dp[j],
                    max_{overlap <= 90}  dp[j] - 0.06 * overlap )
```

Both strands compete in the same chain, so a shadow ORF is only called if
it beats the real gene.  Small overlaps (the usual few bases between
neighbouring bacterial genes) cost little; containment is excluded by the
90 nt cap.

### 7. Filling empty stretches
Prokaryotic (and especially viral) genomes are gene-dense, so a long
stretch without a called gene is itself evidence.  After the chain is
fixed, the best remaining candidate inside such a stretch is accepted on a
much weaker score (`> -20`, or `> -30` for virus-sized inputs) if it is at
least 150 nt (120 for virus-sized), covers at least 45 % (30 %) of the
stretch and overlaps the called genes by at most 90 nt.  Inputs of at most
400 kb in at most 30 contigs are treated as virus-like, because 20 % of the
genes of the dev phage score *negative* under any dicodon model trained on
the rest of that genome - they are only recoverable from the density
argument.  This raised the dev phage from F1 0.845 to 0.913 and left the
bacteria unchanged.

### 8. Iteration
bootstrap (long ORFs) -> predict -> cluster + fit mixture + fit start model
-> predict -> re-fit -> predict (with gap filling).  Three rounds; the
models converge after two.

### Short and mixed contigs
Nothing is trained per contig: all counts are pooled over the whole input,
which is what makes 300-1500 nt contigs workable (they only *use* the
model).  Heterogeneity is handled by the mixture of step 3 instead of by a
per-contig model, and by the fact that both strands are always scanned, so
random contig orientation costs nothing.

### Resources
Single process, numpy only; no GPU, no threads (the thread argument is
accepted and ignored).  Measured here: 0.6 Mb genome 1.5 s, 5.8 Mb single
contig 5 s / 0.4 GB RSS, 1.4 Mb in 1540 contigs of 300-1500 nt 13 s.
14 Mb in 932 contigs of 1-30 kb takes 18 s and 9.4 Mb in 10311 contigs of
300-1500 nt takes 59 s, both against a 1 h cap.  Failures are caught: if the main path raises, or no gene is called, a
plain long-ORF fallback writes a valid GFF3 so an item can never be
unparsable.

## Development commands

```sh
# score on the supplied dev items (scorer from ../score.py)
python3 -I selfscore.py
# parameter sweeps over dev + synthetic sets
python3 -I sweepall.py '[{},{"OVPEN":0.06}]'
# synthetic fragmented / short-contig items built from the dev genomes
python3 -I makefrag.py && python3 -I sc1.py dev2/frag && python3 -I sc1.py dev2/short
# synthetic recoded genomes (reassigned stop codon) and their scores
python3 -I makecode.py && python3 -I sccode.py
# genetic-code probe diagnostics
python3 -I probe_exp.py ; python3 -I probe_exp3.py ; python3 -I probe_exp4.py
# timing / memory
/usr/bin/time -v ./genecaller/run.sh dev2/big/b01/genome.fna /tmp/big.gff3 8
```

Parameters can be overridden through `ORFSLEUTH_<NAME>` environment
variables (used only for the sweeps; the defaults in `class P` are what the
tool ships with).  `ORFSLEUTH_VERBOSE=1` prints the training trace.

## Dev results (mean F1 over the 5 supplied items)

| item | F1 | precision | recall | start acc |
|------|----|-----------|--------|-----------|
| i01 bacterium 0.67 Mb | 0.983 | 0.986 | 0.981 | 0.90 |
| i02 archaeon 0.66 Mb  | 0.991 | 0.990 | 0.993 | 0.89 |
| i03 code 4, 0.58 Mb   | 0.971 | 0.968 | 0.974 | 0.84 |
| i04 phage 40 kb       | 0.913 | 1.000 | 0.839 | 0.77 |
| i05 phage 5 kb        | 0.625 | 0.625 | 0.625 | 0.80 |
| synthetic 1-30 kb contigs, 4 genomes mixed (1.4 Mb / 14 Mb) | 0.975 / 0.974 | 0.989 | 0.961 | 0.89 |
| synthetic 300-1500 nt contigs (1.4 Mb / 9.4 Mb)             | 0.963 / 0.978 | 0.979 | 0.977 | 0.87 |

The two synthetic items are cut from the dev genomes by `makefrag.py` with
coordinate-mapped truth (standard-code genomes only); they exist because
the benchmark's fragmented and short-contig datasets have no counterpart in
`dev/mini`.

## Research references

Only general, published descriptions of the problem were consulted - no
code of another gene finder was read, called, linked or copied:

* the task description's own hints (three-periodic statistics, self
  training from long ORFs, 88 % coding density, overlap of neighbouring
  genes, reassigned stop codons);
* general textbook knowledge of GeneMark-style 3-periodic Markov coding
  models, Glimmer-style long-ORF bootstrapping, Shine-Dalgarno motifs, and
  that gene-dense phage genomes are better explained by ORF-path /
  density arguments than by codon statistics alone (the idea behind step 7).

All numeric parameters were fitted or hand-tuned on the five `dev/mini`
items and the two synthetic items derived from them only.
