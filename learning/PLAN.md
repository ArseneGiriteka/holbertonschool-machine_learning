# Learning journey: plan

This is the map for re-learning every project in this repo. The status of each
project lives in [`../LEARNING_INDEX.md`](../LEARNING_INDEX.md). The notes for
each project live next to this file, one file per project
(`01-plotting.md`, `02-probability.md`, ...).

## How to use this folder

- **Coming back after a break?** Open `LEARNING_INDEX.md`, find the first
  project that is not `terminé`, and read its notes file here.
- **Re-reading a finished project?** Each notes file has prediction questions
  with the answers folded away. Answer them in your head before unfolding.
  If you can't, that part needs another pass.
- **Switching between PC and cloud?** Run `git pull` first. Everything that
  matters is in git: the index, this plan, and the notes.

## How every project runs

0. **Learning objectives.** You paste the official list from the intranet
   (only projects 16 and 17 have it in their README). The notes and the
   playground are organised around it.
1. **Warm-up prediction.** One question on the central idea, before any
   explanation, to find out where you stand.
2. **Walk through your code.** File by file. For each one, you predict what a
   piece does or why it is written that way, then we correct and explain.
3. **Explain it back.** You summarise the project in your own words. This goes
   into the notes file as the recap.
4. **Playground.** An interactive page with sliders for the key ideas of the
   project, published as an artifact you can reopen anywhere.
5. **Close.** The notes file is completed, the index row is set to `terminé`
   with the artifact link and the date, and everything is pushed.

A project is done when you can answer its "you own it when" questions below
without looking at the code.

## The route

The projects fall into five stages. Each stage depends on the ones before it.

### Stage A: tools and chance

| # | Project | The idea to own | You own it when you can answer | Playground |
|---|---------|-----------------|--------------------------------|------------|
| 1 | math/plotting | A chart type is a choice about what question the data answers. Scales change what the eye sees. | Why does an exponential look straight on a log axis? When is a histogram wrong and a bar chart right? | Covariance slider tilting a scatter cloud; linear/log toggle; bin-width slider |
| 2 | math/probability | A distribution is a model of how a kind of randomness behaves. PMF/PDF gives "how likely here", CDF gives "how likely up to here". | Why does Poisson approximate binomial? Why is a PDF value not a probability? What does a z-score measure? | Four distributions with parameter sliders, PDF and CDF side by side |

### Stage B: neural networks from scratch

| # | Project | The idea to own | You own it when you can answer | Playground |
|---|---------|-----------------|--------------------------------|------------|
| 3 | supervised_learning/classification | A neuron is a weighted sum plus a squashing function. Training is: forward pass, measure the cost, push the error backwards, step downhill. | Where does `dZ = A - Y` come from? Why random weights but zero biases? Why does a network without activations collapse into one neuron? | One neuron you train by hand on 2D points; decision boundary moving with each step |
| 4 | supervised_learning/optimization | Plain gradient descent is slow and noisy. Normalisation, mini-batches, momentum, RMSProp, Adam, decay and batch norm each fix one specific problem. | What problem does each one fix? Why does Adam need bias correction? Why normalise inputs? | Optimisers racing down the same loss surface |
| 5 | supervised_learning/error_analysis | Accuracy hides what kind of mistakes a model makes. The confusion matrix shows them. | When is precision the wrong thing to optimise? What do high bias and high variance look like, and what do you do about each? | Threshold slider moving a confusion matrix and its metrics |
| 6 | supervised_learning/regularization | Overfitting is memorising noise. L2, dropout and early stopping each limit the network's freedom in a different way. | Why does L2 shrink weights? Why divide by `keep_prob` in dropout? Why does early stopping act like a regulariser? | Fit a noisy curve; sliders for L2 strength and dropout rate |
| 7 | supervised_learning/keras | The same network as projects 3 to 6, with the library doing the calculus. | What does each Keras call replace from your from-scratch code? Sequential vs functional API: when do you need the second? | Map of "your numpy code" to "the Keras line that replaces it" |

### Stage C: seeing images

| # | Project | The idea to own | You own it when you can answer | Playground |
|---|---------|-----------------|--------------------------------|------------|
| 8 | math/convolutions_and_pooling | A kernel slides over an image and measures "how much does this patch look like me". | Output size for a given padding and stride? Why does "same" padding need that formula? What does pooling throw away? | Draw on a grid, pick a kernel, watch the output; padding and stride sliders |
| 9 | supervised_learning/cnn | A conv layer is a neuron layer with shared weights. Backprop through it is another convolution. | Why share weights? How does the gradient flow back through max pooling? Why did LeNet-5 work? | Step-by-step forward and backward pass through one small conv layer |
| 10 | supervised_learning/deep_cnns | Very deep nets stop training. Skip connections let the gradient pass through. | Why is "learn the residual" easier than "learn the mapping"? Identity vs projection block: when each? | Gradient size per layer, with and without skip connections |
| 11 | supervised_learning/transfer_learning | Early layers learn general features, so you can reuse them and train only the end. | What to freeze and why? Why pre-compute bottleneck features? | Freeze-depth slider against data size and accuracy |
| 12 | supervised_learning/object_detection | YOLO predicts boxes on a grid in one pass, then cleans up with thresholds and non-max suppression. | What do the raw outputs mean? What do anchors do? How does NMS decide which boxes survive? | Overlapping boxes with IoU and score threshold sliders |
| 13 | supervised_learning/neural_style_transfer | Content is "which features fire"; style is "which features fire together" (Gram matrix). You optimise the image, not the network. | Why does a Gram matrix capture style? Why are style layers shallow and deep, but content only deep? | Gram matrix of small patterns; content/style weight slider |

### Stage D: trees, and the maths behind what comes next

| # | Project | The idea to own | You own it when you can answer | Playground |
|---|---------|-----------------|--------------------------------|------------|
| 14 | supervised_learning/decision_tree | A tree asks yes/no questions that make the groups purer. A forest averages many imperfect trees. | What does Gini measure? Why do random forests beat one tree? How does an isolation tree find outliers? | Grow a tree split by split on 2D points; forest vote |
| 15 | math/advanced_linear_algebra | The determinant is how much a matrix scales volume. Definiteness is the shape of the bowl a matrix describes. | What does determinant zero mean geometrically? Why does positive definite mean "has a single minimum"? | 2×2 matrix sliders transforming a unit square; the quadratic-form surface |
| 16 | math/multivariate_prob | Covariance describes how variables move together; the multivariate normal is a bell with a tilt. | Covariance vs correlation? What does each entry of the covariance matrix do to the cloud? | Extends playground 1: full 2D Gaussian with contours |
| 17 | math/bayesian_prob | Belief after data = belief before × how well each hypothesis explains the data, renormalised. | Likelihood vs posterior? What does the marginal do? How does the prior fade with more data? | Drug-trial posterior updating as you add patients |

### Stage E: learning without labels

| # | Project | The idea to own | You own it when you can answer | Playground |
|---|---------|-----------------|--------------------------------|------------|
| 18 | unsupervised_learning/dimensionality_reduction | PCA finds the directions where the data varies most and drops the rest. | Why SVD? What does "keep 95% of the variance" mean? What is lost? | Rotate a projection axis and watch the kept variance |
| 19 | unsupervised_learning/clustering | K-means assigns hard labels; a GMM assigns probabilities and learns them with EM. | Why can K-means get stuck? What do the E step and M step each do? What does BIC trade off? | K-means and EM, one step at a time |
| 20 | unsupervised_learning/hyperparameter_tuning | A Gaussian process is a belief over functions. Bayesian optimisation uses it to decide where to try next. | What does the kernel encode? Why is uncertainty low near sampled points? What does expected improvement balance? | Click to sample a hidden function; watch the GP and the acquisition function update |

Skipped because already mastered: math/linear_algebra, math/calculus.

## Threads that run through the route

These ideas come back several times. Each return should feel easier than the last.

- **Covariance:** first seen as two numbers in a scatter plot (1), then formally (16), then as the thing PCA diagonalises (18), the shape of GMM clusters (19), and the kernel of a Gaussian process (20).
- **The normal distribution:** one variable (2), many variables (16), mixtures (19), over functions (20).
- **Gradient descent:** by hand (3), improved (4), restrained (6), delegated (7), through convolutions (9), through 50 layers (10), on an image instead of weights (13).
- **Bayes' rule:** stated (17), then used in EM's E step (19) and in the GP posterior (20).
- **Positive definiteness:** defined (15), then required of every covariance matrix (16, 19) and every kernel matrix (20).
