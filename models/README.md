# Models

Each folder holds one version of AMICI with batch correction, with its own code and README. All of them subclass the `AMICI` model from `amici-st`; AMICI itself is not edited.

AMICI predicts each cell's expression as its cell type's baseline plus a neighborhood residual `r(c)`, learned by attention over neighboring cells. When several slices are trained together, the original AMICI has one baseline per cell type, so a technical shift between slices can only be explained by the residual, which is the part of the model used to infer cell-cell interactions. Each version below changes a different part of the model so that batch effects aren't mistaken for interactions.

| Folder | Model | Per-batch baseline | Residual centering | Neighbor input centering |
|---|---|:---:|:---:|:---:|
| [`batch_baseline/`](batch_baseline/README.md) | AMICIBaseline | ✓ | | |
| [`residual_centering/`](residual_centering/README.md) | [model name] | [✓] | ✓ | |
| [`input_centering/`](input_centering/README.md) | [model name] | | | ✓ |
| [`[folder]/`]([folder]/README.md) | [model name, e.g. baseline + residual + input centering] | [✓] | [✓] | [✓] |

What each change does:

- **Per-batch baseline:** each (slice, cell type) gets its own baseline mean, so an additive shift between slices is absorbed by the baseline instead of by the residual.
- **Residual centering:** the residual `r(c)` is forced to average 0 within each (slice, cell type) group, so attention can't add a group-wide shift back in. [Describe how it's enforced.]
- **Neighbor input centering:** neighbors' expression is centered before it goes into the neighbor MLP, so a slice-wide shift in the senders doesn't change their influence. [Describe what it's centered on, e.g. the (slice, cell type) mean.]

The results in the report use: [list the versions, e.g. original AMICI and AMICIBaseline on the 3ct benchmark].

## How the models are run

The experiment runners in `experiments/` train and evaluate every version with the same AMICI benchmark scripts (`amici_benchmark/`), sweep grid and train/test split, so the only difference between runs is the model class. See each experiment folder's README for the commands.