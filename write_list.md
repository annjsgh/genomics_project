\subsubsection{Replacing Summation with Set Transformer}

We replace GEARS' original operation of directly summing the embeddings of different perturbed genes with a complete Set Transformer. The module consists of two Set Attention Blocks and one Pooling by Multihead Attention module, with an embedding dimension of 64 and 4 attention heads. Self-Attention is used to learn interactions among different perturbed genes. The resulting combined representation is then passed to the original fusion MLP and expression decoder. All modules are trained jointly.

\subsubsection{Residual Adaptation with Frozen GEARS}

We retain the original summation operation in GEARS and add an additional Attention branch to learn interaction information among perturbed genes, which is used as a correction to the original combined representation.

The original GEARS composition is:

\[
h_{\mathrm{GEARS}}=h_A+h_B
\]

After adding the residual branch:

\[
h_{\mathrm{new}}=h_{\mathrm{GEARS}}+h_{\mathrm{residual}}
\]

where the residual is defined as:

\[
h_{\mathrm{residual}}
=0.1W\left(\sum_{g\in S}\operatorname{SAB}(H_S)_g\right)
\]

Here, \(H_S\) represents the set of embeddings of all perturbed genes, and SAB is used to learn interactions among genes. During training, the original GEARS parameters are frozen, and only the newly added Attention module and its output layer are updated. In addition, to investigate whether improvements come from attention-based interactions among genes or simply from adding a learnable neural network module, we also tried an MLP-based control method without Attention. In this method, the embedding of each gene is independently transformed using an MLP, and the resulting representations are summed to obtain the residual.

\subsubsection{Joint Training of the Residual Structure and GEARS}

We follow the summation-plus-residual structure of the second method. The difference is that the original GEARS parameters are no longer frozen. Instead, the original GEARS and the newly added modules are trained together, allowing them to jointly adjust the gene representations and combined perturbation representations. Similarly, both SAB Attention and MLP residual branches are compared.

根据以上method部分写\section{Preliminary Results}部分，以下是一个大纲和一些我希望提到的点
\section{Preliminary Results}
% 初步结果（Preliminary results）：到目前为止，你发现了什么？例如，数据中存在的任何问题、基线方法的性能等。即使你尝试的某些方法（例如模型）没有奏效，也完全可以（甚至是值得鼓励的！）展示这些结果。起初，你可能会觉得将“方法”和“结果”分开有些奇怪，但学术论文就是这样写的！

评估时记得加上针对差异表达最显著的基因
（top differentially expressed genes）的表达变化，
计算决定系数（$R^2$）和 Pearson 相关系数。
\subsection{Experimental Setup}
精简写，篇幅有限，不写也行

\subsection{Baseline Performance}

% Original GEARS results
% Additive and no-change baseline results,

\subsection{Proposed Model Performance}

求和＋Set Transformer 残差提升了，但是用mlp提升的甚至更多
另外之前预想的是可能加了embedding再用比较好
% 对于两个基因，Self-Attention 只有一个 \(2\times2\) 的 Attention 矩阵。模型可以学习两者之间的关系，但这种交互规模非常小。
% 而且 Norman 的双基因组合只有约 130 种，Set Transformer 带来的额外参数可能增加过拟合风险。

两种方法改善了 DE 基因指标，但牺牲了全基因预测表现，不能说 GEARS 的整体性能全面提升。