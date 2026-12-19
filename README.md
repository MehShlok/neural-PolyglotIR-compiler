# Neural Compiler Prototype
```
This is my weekend project which I've finally got some time to pursue. It's a Polyglot Neural IR Compiler: an end-to-end neural compiler that maps source code from multiple languages into one shared, continuous, executable representation. Continual learning is how I want to extend that representation as new languages arrive.
```

**[UNDER CONSTRUCTION]** A first narrow slice of the Python/Java shared Neural IR project. [Try the live loop explorer](https://mehshlok.github.io/neural-ir-compiler/).

## What is here

- A Python front end based on Python's built-in AST parser.
- A deliberately restricted Java front end for one counted int loop that prints its counter. It accepts the standard Main.main wrapper used in the example.
- A shared control-flow graph with explicit initialize, compare, print, increment, and halt operations; learned vectors are attached to its nodes.
- A small NIR interpreter that executes this graph.
- Separate learnable token embeddings and recurrent encoders for Python and Java syntax fragments. Both project to the configured shared dimension.
- Integer literals are represented by sign and ordered digit tokens so different numeric values can share learned digit features.
- A paired objective that matches equivalent NIR roles, separates mismatched roles, preserves pairwise geometry, and uses different-output loops as semantic negatives.

## Current boundary

The front ends recognize counted `for` loops and equivalent `while` loops with constant bounds, a step of +1, and printing the loop variable. This is an architecture prototype, not a general Python or Java compiler.

The source adapters read actual syntax tokens from the supported loop header and body, then encode those fragments into node vectors. They lower the supported syntax to a common graph deterministically. The interpreter uses the explicit operations and edges; the vectors do not define execution. A trained checkpoint currently covers one syntax family only, and the included alignment result is not evidence of general semantic transfer.

## Run the demonstration

From the project directory, run:

    python -m neural_ir.demo

## Train the initial alignment baseline

The script creates 25 training pairs and 4 held-out pairs by using the same loop bounds to generate both language versions. Pairs mix `for` and `while` syntax; held-out pairs also vary numeric bounds and include explicit Python steps and unbraced Java bodies. This is a small syntax-shift check within the same loop semantics, not broad language generalization. It saves a local checkpoint under neural_ir/checkpoints.

    python -m neural_ir.training --epochs 80

## Compare source behavior with NIR

This compiles and runs the Java source, runs the Python source, and compares both outputs with the NIR interpreter. If java and javac on PATH do not work, pass the JDK bin directory.

    python -m neural_ir.validation --jdk-bin "C:\Program Files\Java\jdk-24\bin"

## Source-grounded endpoint experiment

The structured endpoint adapter estimates offsets from indexing patterns in CPython and OpenJDK sources. Its signed-offset runtime check compares Python, Java, and the IR interpreter. See [experiment setup](outputs/ENDPOINT_EXPERIMENT.md) for the pinned external alignment dependency. Install PyTorch, NumPy, SciPy, scikit-learn, threadpoolctl and tqdm in the Python environment. Follow the experiment setup before running modules that import unpaired-rosetta.

    python -m neural_ir.check_grounded_execution

## Attribution

The original project material is distributed under the [Apache License 2.0](LICENSE). Project attribution is in [NOTICE](NOTICE). If you use Neural IR in research, please cite the revision you used with [CITATION.cff](CITATION.cff). External dependencies, CPython and OpenJDK sources, and the upstream vec2vec and unpaired-rosetta projects retain their own licenses. Extracted source evidence can be regenerated locally using neural_ir.index_evidence and neural_ir.allocation_evidence.

## Browser demo

The [live geometric demo](https://mehshlok.github.io/neural-ir-compiler/) runs the exported neural weights locally in the browser. Choose **Try an off-by-one edit**, then move the Java vector by +1 step. The output changes while the source stays fixed. Open docs/index.html for offline use.

The browser model is separate from the earlier paired recurrent baseline. A parser extracts three endpoint spellings and two numeric literals. A character MLP (35 inputs, 16 tanh units, 4 latent coordinates) learns from unpaired source-index counts. Two fitted orthonormal directions carry the start and written endpoint shift. The executor receives only the latent vector and the runtime input. It projects, rounds, and executes a fixed ascending print loop. The manifold plot projects real model encodings. Its planar structure and coordinate meanings are architectural priors. Only three spellings are supported.

Train from the bundled source-derived counts with Python and PyTorch, then run the native differential check with Node and a JDK supporting Java source-file mode (optionally pass --jdk-bin).

    python -m neural_ir.geometric_model
    python -m neural_ir.check_geometric_execution

The trainer can rebuild the counts with --rebuild-counts after running the two source miners. It exports docs/weights.js and outputs/geometric-fit.json. The fit uses a form-balanced lower-decile loss on negated observed index shifts, with penalties for start drift and distance from the plane. The release checks three seeds, omission of each inclusive Java evidence file, native execution, a vector displacement, and removal of the learned spelling signal.

## Continual-learning experiments

Run the controlled operator benchmark with Python, NumPy, Node.js, and a Java runtime supporting source-file mode. Run the loop retention comparison with PyTorch as well. Both commands accept an optional --java path.

    python -m neural_ir.continual_methods
    python -m neural_ir.projected_endpoints

The first benchmark learns a masked operator from generated helper definitions in Python, Java, JavaScript and SQLite. It scores previously seen helper names on seven native execution inputs. All neural arms use the same frozen nonlinear features and update a linear readout. Replay keeps a reservoir of name/operator pairs. Projection stores a basis of old feature directions and fits the new batch in their orthogonal complement. Merging sums independently fitted readout updates, and the editing baseline applies one rank-one update per definition. The lookup control stores each observed binding. Results at each language stage are in [the four-language measurements](outputs/continual-methods.json).

The second experiment uses the original unpaired index observations. It compares updating only the final neural layer with projecting those same updates to preserve its previous outputs for the two Java spellings. See [the native endpoint measurements](outputs/projected-endpoints.json).

## Held-out program composition

[Explore eight reductions](https://mehshlok.github.io/neural-ir-compiler/composition.html) and inspect the integer operands, carried value and yield for each loop. The Python frontend uses the standard AST and the Java frontend uses javalang. Both lower a restricted one-accumulator snippet into the same integer block representation, inspired by [MLIR structured control flow](https://mlir.llvm.org/docs/Dialects/SCFDialect/#scffor-scfforop). This implementation runs its own IR.

    python -m pip install numpy javalang==0.13.0
    python -m neural_ir.check_composition

Use a CPython installation with Lib/test/decimaltestdata and a JDK with source-file mode on PATH, or pass --java followed by the executable path. This command refits the arithmetic models, generates the plans, and compares printed outputs against both native runtimes. It reuses the released endpoint model. The replay-free source-only arm fits the spelling readout to three CPython operator functions using explicit primitive names. The separately supervised arm uses small, exact integer equations from decTest to infer coefficients over a supplied bilinear basis and factorizes the coefficient matrix to obtain latent coordinates. Neither arithmetic fit includes loop programs. Both frontends share the source spellings for integer addition, subtraction and multiplication. The evaluated subset requires safe signed 32-bit arithmetic, one counted loop, one carried integer and one final print.

## Inferring loop state

Run the structural experiment with the same dependencies as the composition check.

    python -m neural_ir.check_structural_region

The experiment fits a local backwards dependency rule from generated straight-line assignments using symbolic substitution as the teacher. It applies the fitted rule repeatedly across a counted loop to infer which variables to carry. A deterministic dataflow analysis provides a matched baseline. A one-slot intervention tests whether the extra state affects outputs. The compiler emits a function for the Python runtime and applies Java int wrapping for Java arithmetic. It evaluates zero through three carried values, zero iterations, overwrites, and an overflow case against native Python and Java. The grammar, iteration boundary, fixed-point algorithm and language-specific number semantics are supplied. [Measurements](outputs/structural-region.json)

### Conditional updates

Run the held-out branch experiment with the same Python and Java setup.

    python -m neural_ir.check_conditional_joins

Both frontends support integer comparisons and nested assignments inside the counted loop. Each arm starts with the incoming variable definitions. When the arms produce different definitions for a name, the compiler records the two incoming edges of a join and emits a move on each path. An omitted else reuses the incoming definition. The fitted straight-line dependency rule is reused inside the arms; the compiler supplies comparison semantics, branch traversal and merging. The evaluator checks the join wiring, native outputs and always-true, always-false and inverted-guard controls. [Conditional experiment results](outputs/conditional-joins.json)

### Learning the incoming edges

    python -m neural_ir.check_learned_joins

A pairwise logistic ranker fits two features (identifier equality and relative write position) from statically labeled synthetic straight-line assignments. At each join it chooses the incoming definition separately on each supplied predecessor path. Predicted edges feed code generation directly. Scope, candidate histories, join locations and the branch condition are supplied by the compiler. The benchmark compares the selector to exact reaching definitions and native execution across seven program shapes, their renamed variants and both languages. It includes equal-value overwrites where output equality can hide a wrong edge. [Measurements and control errors](outputs/learned-joins.json)

### Learning whether a join is needed

    python -m neural_ir.check_join_placement

A two-feature logistic gate is fitted on 400 synthetic straight-line prefix/continuation examples per seed. Training labels come from tracking one perturbed source binding through a shared continuation. At evaluation the compiler supplies a loop-body control-flow graph, compares predecessor definition identities, and propagates downstream uses backwards with the fitted dependency rule. The gate scores variable/boundary pairs inside the loop body; the existing selector supplies operands for emitted joins. The loop header and its carried state remain separately inferred. Hand-audited placement, native outputs, and no-join, differing-definitions-only and exact symbolic controls are reported in [placement measurements](outputs/join-placement.json).

### Predicting executable paths from source

    python -m neural_ir.check_source_paths

The standalone path experiment takes generated Python or Java snippets with assignments, nested if/else, one counted while loop and a final print. A lexer supplies statement categories and indentation/brace depth. A decision tree ranks candidate statement destinations from positions, relative depths and lexical markers between the statements. Each prediction becomes a program-counter update. Branch outcomes and statement arithmetic are supplied. The model receives no parsed successor edges at inference.

Training uses 80 Python program shapes. The static-teacher arm gets successor labels from the synthetic program generator; the source-only control predicts the next executable line in textual order. Evaluation uses 24 unseen shapes rendered in both languages and five integer inputs. Instrumented CPython and JVM runs supply reference traces, including guard outcomes. Graph structure and formatting are normalized, so the two language renderings are paired checks. See [scores and failed edge examples](outputs/source-paths.json). Install scikit-learn and NumPy and use a Java runtime with source-file mode (or pass --java).

### Learning where a nested block resumes

Run `python -m neural_ir.check_continuations` to compare the flat destination ranker with a model that keeps track of where each enclosing block resumes. Both train on the same 80 generated Python shapes. The second model learns branch destinations and block-exit choices from generator-supplied edges. The implementation supplies statement categories, lexical nesting, sibling order and the continuation stack.

On 36 fresh shapes rendered in both languages, the stack model recovered all 36 graphs and all 180 native traces per language. The flat ranker recovered 12 graphs and 117 traces. Training the stack model to predict the next textual statement recovered zero graphs. These paired results cover nested conditionals inside a counted loop. Learning the paths from unlabeled source remains open. [Per-depth results and controls](outputs/continuations.json)

A source-only control with explicit `if`, `else`, and `while` rules also recovered 36/36 graphs and 180/180 traces per language on the same test. Thus the trained dispatch did not improve on known syntax rules in this domain. The source-only next-line target is a weak control, not a ceiling for source-only methods.

### Unlabeled source path probe

Run `python -m neural_ir.check_unlabeled_paths`. Training uses 80 Python snippets with no execution labels. A fixed syntax rule creates path targets from their text, and a destination ranker fits those targets. On three independently written programs rendered in Python and Java, it recovered two graphs and 12 of 15 native traces per language. A next-line target recovered zero; the syntax rule recovered all three graphs and 15 traces. This probes whether the ranker transfers source-derived targets outside the generator. It does not establish unsupervised discovery of control-flow semantics, because the target generator supplies those semantics. [Results](outputs/unlabeled-paths.json)

### Real-source corpus

Run `python -m neural_ir.build_real_corpus` and `python -m neural_ir.audit_real_corpus` to regenerate the pinned source-only corpus and its audit. Training contains [Requests](https://github.com/psf/requests), [Click](https://github.com/pallets/click), [Commons Lang](https://github.com/apache/commons-lang), and [Commons IO](https://github.com/apache/commons-io). Testing holds out entire [Rich](https://github.com/Textualize/rich) and [Gson](https://github.com/google/gson) projects. The 355 selected production files comprise 195 train and 160 test files. There are no exact or whitespace-normalized duplicate files across splits. The nearest cross-split character five-gram TF-IDF cosine scores are 0.323 for Python and 0.613 for Java, with none at or above 0.90. Selection rules, commit pins, paths, hashes, and licenses are in the [manifest](outputs/source-corpus-manifest.json); the [similarity audit](outputs/source-corpus-audit.json) records the closest pairs. Raw source downloads remain local under the original projects' licenses. This corpus has not yet been used to train or evaluate a compiler.

### Masked control keywords on real source

Run `python -m neural_ir.masked_control` with PyTorch, NumPy, SciPy and scikit-learn. A shared embedding/MLP model predicts 13 masked control keywords from 12 tokens on each side, using 10,570 source occurrences in the training projects and 6,777 in held-out Rich/Gson. Eight fixed epochs, three seeds, no test-based checkpoint selection. Python accuracy was 57.1–60.0% versus 52.4% for nearest-neighbor-token logistic regression and 20.4% for the train-majority label. Java accuracy was 74.4–76.5% versus 79.1% and 29.6%. Shuffling context positions reduced neural accuracy to 24.3–26.2% Python and 27.5–29.1% Java. The neural model receives a wider context than the local logistic baseline. Comments and strings remain in raw text, so examples include textual keyword mentions. This measures masked source recovery; it supplies no evidence yet for executable path inference. [Metrics and per-keyword counts](outputs/masked-control.json)

### Does source pretraining improve path prediction?

Run `python -m neural_ir.pretrain_paths`. A frozen 64-dimensional encoder is either randomly initialized or pretrained for eight epochs on 5,560 masked control-keyword occurrences from training projects. Comments and literal contents are removed. Both encoder arms feed identical scaled logistic probes with source/candidate representations, elementwise differences/products, branch arm, relative statement position, and exit indicator. AST traversal supplies candidate statements and supervised normal-flow edges to the probe. Python functions are restricted to assignments, expressions, return, pass, if/else and while without loop-else; 47 training functions and 28 held-out Rich functions survived filtering. Java contributes only source pretraining in this experiment.

On 331 held-out edges, random encoders scored 16.92/14.20/14.50% for seeds 7/19/31; pretrained encoders scored 16.01/18.73/14.80%. The next-statement baseline scored 74.32%. Pretraining improved two seeds and reduced one, with poor absolute prediction in both arms. This restricted probe provides no useful path-prediction result. Static normal-flow labels omit exceptional and callee behavior. No native execution evaluation was performed. The initial additive-only probe also showed mixed changes; pairwise features were then added equally to both arms as a diagnostic revision. [Final metrics](outputs/pretrain-paths.json)

### Diagnosing poor frozen path probes

Run `python -m neural_ir.diagnose_paths` and `python -m neural_ir.structural_path_probe` (set `OMP_NUM_THREADS=4` for the latter). The original linear probe had signed distance but no absolute distance or next-statement indicator. Its score cannot express a local positional preference using signed distance alone. Adding these positional features equally to the frozen encoder arms raised correct edges to 236–243/331, but all six probes still recovered zero complete graphs. A position-only linear probe reached 246/331 while missing every nonsequential edge. The source encoder also masks the statement's leading token and discards indentation, limiting direct access to structural evidence.

Using a fixed nonlinear boosted-tree probe, position features recovered 293/331 edges and 10/28 complete graphs. Adding visible leading keywords raised this to 305 edges and 15 graphs. Adding raw indentation and minimum intervening indentation raised it to 315 edges (95.17%) and 17 graphs, including 69/85 nonsequential edges and 53/61 false-arm edges. These structural features are extracted from raw lines at AST-supplied statement boundaries. The tree fits AST-derived edge labels on the same 47 training functions. This result supports improving the probe and preserving visible structure; it establishes no pretraining advantage. All diagnostics reuse the previous 28 Rich functions, so a fresh project is needed for confirmation. Static normal-flow scoring omits runtime exceptions and callee behavior. [Matched encoder diagnostics](outputs/path-diagnosis.json) and [structural ablations](outputs/structural-path-probe.json).

### Fresh-project confirmation with visible structure

Run `OMP_NUM_THREADS=4 python -m neural_ir.fresh_project_paths` (PowerShell: set `$env:OMP_NUM_THREADS='4'` before running Python). The fresh held-out project is urllib3 at commit `2cb4be9effbdb919d95b20b7142d71826f5d103b`, MIT licensed. The pinned selection contains 34 source files and 37 eligible restricted Python functions, with 379 static normal-flow edges. Training remains the same 47 Python functions, and masked pretraining uses only the original training projects. Settings were fixed from the previous diagnosis before scoring this project. No exact source-file overlap was found; maximum character five-gram cosine similarity with training files was 0.508.

All arms receive identical visible keyword, relative-position and indentation features. Representation arms additionally receive frozen local-context representations and the embedding of the visible leading token. The same boosted-tree probe settings fit AST-derived path labels in every arm. Structural features alone recovered 358/379 edges (94.46%), 91/112 nonsequential edges, and 21/37 complete graphs. Random representations recovered 353/354/354 edges for seeds 7/19/31; pretrained representations recovered 353/352/354. Their complete-graph counts were 21/20/20 and 20/20/20. Thus the structural improvement transferred, while this pretraining objective showed no improvement over random representations. This remains a static supervised Python test with supplied statement boundaries; native execution, exceptional flow, callee behavior and Java path transfer are untested. [Pinned provenance and full metrics](outputs/fresh-project-paths.json)

### Pretraining on block continuation

Run `OMP_NUM_THREADS=4 python -m neural_ir.block_pretraining` (set the environment variable separately in PowerShell). Previous keyword masking optimized local lexical recovery; the diagnosis also showed that indentation and nonlinear positional reasoning carried most path accuracy. This experiment changes the training signal toward visible block structure.

The encoder sees 12 preceding tokens and up to 12 tokens on the current line, including its leading keyword, with future lines excluded. From 7,967 line transitions in the original Python training projects it predicts the next lexical line's leading keyword class and, in the joint objective, whether indentation increases, stays equal, or decreases. Comments and literal contents are removed. Controls use the same inputs, initialization, batches, eight epochs and three seeds: random weights, next-keyword-only training, and joint training with shuffled indentation labels. Probe labels remain supervised AST normal-flow edges. Every probe receives the same visible structural features and uses the fixed boosted-tree settings from the previous test. This isolates the added indentation objective within this experiment; Python-only training and causal inputs differ from the older masked-keyword experiment.

On the reused urllib3 set (37 functions, 379 edges), random representations recovered 356/356/355 edges and 21/21/21 complete graphs. Next-keyword-only recovered 353/353/356 edges and 20/19/21 graphs. Joint block training recovered 357/357/356 edges and 23/22/22 graphs. Shuffled indentation recovered 355/354/353 edges and 21/20/20 graphs. The joint objective improved each random seed by one edge and one or two complete graphs. This small diagnostic gain requires independent-project confirmation. It still trails the prior structural-only model's 358 edges, though that model recovered 21 graphs. Predicting textual indentation transitions supplies structural self-supervision; runtime control-flow semantics, native traces, and Java path prediction remain untested. [Full results and training losses](outputs/block-pretraining.json)

The [live path comparison](https://mehshlok.github.io/neural-PolyglotIR-compiler/paths.html) displays saved predictions for all 37 urllib3 functions across three seeds, with corrected/broken edge comparisons and pinned source attribution. Regenerate its data with `python -m neural_ir.block_pretraining`.

### Further project confirmation: Jinja

Run `python -m neural_ir.prepare_jinja_paths`, then `python -m neural_ir.block_pretraining --manifest outputs/jinja-path-manifest.json --output outputs/jinja-block-pretraining.json --no-demo`. Jinja is pinned at commit `5ef70112a1ff19c05324ff889dd30405b1002044`, BSD-3-Clause licensed. The 24 selected source files contain 66 eligible restricted functions and 717 static normal-flow edges. No exact or token-normalized file overlap was found with training; maximum character five-gram cosine similarity was 0.374. Training projects, eight epochs, three seeds, causal inputs, structural features, and fixed probe settings match the previous experiment. No Jinja results were used for tuning.

For seeds 7/19/31, random representations recovered 631/628/629 edges and 25/23/25 complete graphs. Joint block pretraining recovered 627/628/630 edges and 23/24/24 graphs. Keyword-only recovered 628/628/627 edges and 23/25/24 graphs. Shuffled-indent recovered 630/623/631 edges and 24/23/25 graphs. Structural-only recovered 635 edges and 25 graphs. The small urllib3 gain did not consistently replicate: joint training changed random edge counts by -4/0/+1 and graph counts by -2/+1/-1. No general pretraining advantage is established. This remains AST-supervised static Python path scoring; native runtime behavior and Java paths are untested. [Pinned source manifest and overlap audit](outputs/jinja-path-manifest.json) · [Full metrics](outputs/jinja-block-pretraining.json).

### Diagnosing Jinja generalization

Run `OMP_NUM_THREADS=4 python -m neural_ir.jinja_diagnosis`. All 82 original structural-probe errors were on nonsequential edges. Disjoint error groups were 35 other jumps, 25 false-arm jumps, 14 loop-back edges, 6 loop-header edges and 2 elif edges. The 47 eligible training functions contained zero while statements; Jinja contained 14. Thus loop-path supervision was absent despite the broader source pretraining corpus. The local causal encoder also sees only preceding/current-line tokens and cannot directly inspect a distant block boundary.

Controlled structural interventions on the now-exposed Jinja diagnostic set gave 630/717 edges and 23/66 graphs for elif normalization alone; 631 edges and 26 graphs for added gap-depth comparisons alone; and 640 edges and 26 graphs for both. Retaining otherwise-supported training functions whose docstrings had caused rejection increased training functions to 98, with one while statement. Using the original structural features and unchanged probe settings on this expanded training set recovered 637 edges and 31 graphs. All 14 loop-back edges still failed. This is a supervised coverage/feature improvement, requiring independent confirmation. [Counts and error breakdowns](outputs/jinja-diagnosis.json)

A longer-range self-supervised objective was also tested with `python -m neural_ir.block_pretraining --manifest outputs/jinja-path-manifest.json --output outputs/jinja-continuation-pretraining.json --no-demo --continuation`. From 7,922 training line transitions it predicts the first subsequent same-or-lower-indented lexical line's leading keyword and distance bucket (one line, two to five, more than five), using the same local causal token input. These targets derive from source indentation, not execution edges. Random encoders recovered 631/628/629 edges and 25/23/25 graphs. The joint continuation objective recovered 628/629/630 edges and 24/25/24 graphs. Shuffling distance targets recovered 629/629/632 edges and 25/23/26 graphs. Result keys retain the original names `joint_block` and `shuffled_indent`; in this mode the auxiliary target is distance. No consistent advantage over random or shuffled controls emerged. The data differs slightly from the immediate-line objective because file-tail examples without a continuation are excluded. Native execution and Java paths remain untested. [Full continuation metrics](outputs/jinja-continuation-pretraining.json)
