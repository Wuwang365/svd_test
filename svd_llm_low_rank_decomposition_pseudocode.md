# SVD-LLM 低秩分解部分伪代码

> 说明：该伪代码只保留 **低秩分解/压缩** 部分，即：
> 1. 截断感知数据白化（truncation-aware data whitening）
> 2. 基于 `WS` 的 SVD 分解与奇异值截断
>
> **不包含** 论文中的参数更新/LoRA 微调部分。

## 1. 核心思路

对于待压缩的每个权重矩阵 `W`：

1. 用校准数据收集其输入激活 `X`
2. 计算白化矩阵 `S = chol(XX^T)`
3. 对 `W S` 做奇异值分解：`U, Σ, V = SVD(W S)`
4. 按目标压缩率截断较小奇异值，得到 `Σ_trunc`
5. 构造两个低秩矩阵：
   - `W_u' = U (Σ_trunc)^(1/2)`
   - `W_v' = (Σ_trunc)^(1/2) V^T S^{-1}`
6. 用 `W_u'` 和 `W_v'` 替换原始权重 `W`

---

## 2. 伪代码

```text
Algorithm: SVD-LLM Low-Rank Decomposition Only
Input:
    M          # 原始模型
    C          # 校准数据
    R          # 目标压缩率 / 或等价的目标秩配置
Output:
    M_comp     # 仅完成低秩分解后的压缩模型

Procedure SVD_LLM_LOW_RANK_ONLY(M, C, R):

    # ---------- Stage 1: 计算每个待压缩权重对应的白化矩阵 ----------
    SetW <- GetCompressibleWeights(M)
    SetS <- empty map

    for each weight matrix W in SetW do
        X <- CollectInputActivation(model=M, weight=W, calibration_data=C)
        S <- CholeskyDecomposition(X * X^T)
        SetS[W] <- S
    end for

    # ---------- Stage 2: 对每个权重执行低秩分解 ----------
    M_comp <- CopyModelStructure(M)

    for each weight matrix W in SetW do
        S <- SetS[W]

        # 对白化后的权重做 SVD
        [U, Sigma, V] <- SVD(W * S)

        # 根据目标压缩率 R 决定保留的奇异值/秩
        Sigma_trunc <- TruncateSmallSingularValues(Sigma, target_ratio=R)

        # 构造两个低秩矩阵
        W_u_prime <- U * sqrt(Sigma_trunc)
        W_v_prime <- sqrt(Sigma_trunc) * V^T * inverse(S)

        # 用两个低秩因子替换原始矩阵 W
        ReplaceWeightWithLowRankFactors(
            model=M_comp,
            original_weight=W,
            left_factor=W_u_prime,
            right_factor=W_v_prime
        )
    end for

    return M_comp
end Procedure
```

---

## 3. 更贴近论文表述的分模块版本

### 3.1 截断感知数据白化

```text
Procedure TRUNCATION_AWARE_DATA_WHITENING(M, C):
    SetW <- GetCompressibleWeights(M)
    SetS <- empty map

    for each weight matrix W in SetW do
        X <- CollectInputActivation(model=M, weight=W, calibration_data=C)
        S <- CholeskyDecomposition(X * X^T)
        SetS[W] <- S
    end for

    return SetS
end Procedure
```

### 3.2 低秩分解与替换

```text
Procedure LOW_RANK_DECOMPOSE_AND_REPLACE(M, SetS, R):
    SetW <- GetCompressibleWeights(M)
    M_comp <- CopyModelStructure(M)

    for each weight matrix W in SetW do
        S <- SetS[W]
        [U, Sigma, V] <- SVD(W * S)
        Sigma_trunc <- TruncateSmallSingularValues(Sigma, target_ratio=R)

        W_u_prime <- U * sqrt(Sigma_trunc)
        W_v_prime <- sqrt(Sigma_trunc) * V^T * inverse(S)

        ReplaceWeightWithLowRankFactors(M_comp, W, W_u_prime, W_v_prime)
    end for

    return M_comp
end Procedure
```

### 3.3 总流程

```text
Procedure MAIN(M, C, R):
    SetS <- TRUNCATION_AWARE_DATA_WHITENING(M, C)
    M_comp <- LOW_RANK_DECOMPOSE_AND_REPLACE(M, SetS, R)
    return M_comp
end Procedure
```

---

## 4. 实现备注

- `GetCompressibleWeights(M)`：返回模型中需要压缩的线性层权重矩阵集合。
- `CollectInputActivation(...)`：用校准数据前向传播，收集某个权重矩阵对应的输入激活。
- `TruncateSmallSingularValues(...)`：按目标压缩率决定保留秩 `r`，并将其余较小奇异值置零。
- `sqrt(Sigma_trunc)`：由于 `Sigma_trunc` 是对角矩阵，因此可对角元素逐个开平方。
- 替换后原矩阵近似为：
  `W' = W_u' W_v' = U Sigma_trunc V^T S^{-1}`
- 这份伪代码故意省略了论文中的 **Parameter Update with Sequential Low-rank Approximation**，因此输出的是“仅完成分解后的压缩模型”，不是论文最终的完整 SVD-LLM 版本。

---

## 5. 一句话版本

```text
先用校准激活构造白化矩阵 S，再对 WS 做 SVD，并把截断后的结果拆成 W_u' 和 W_v' 两个低秩矩阵来替换原始权重 W。
```
