import numpy as np
import itertools
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
import torch.distributions as D
from torch.utils.data import DataLoader, TensorDataset
import anndata as ad
import networkx as nx
from sklearn.preprocessing import StandardScaler

torch.cuda.empty_cache()
Tensor = torch.cuda.FloatTensor

# ----------------------- GraphEncoder -----------------------
class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(GCNLayer, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.leaky_relu = nn.LeakyReLU(0.2)
    def forward(self, x, adj):
        support = self.linear(x)
        out = torch.matmul(adj, support)
        out = self.leaky_relu(out)
        return out

class GraphEncoder(nn.Module):
    def __init__(self, n_nodes, z_dim):
        """
        n_nodes: 图中节点数 = n_genes + n_peaks
        z_dim: 每个节点的隐变量维度
        """
        super(GraphEncoder, self).__init__()
        self.n_nodes = n_nodes
        self.z_dim = z_dim
        # 初始化每个节点的初始特征，维度设为 z_dim
        self.node_features = nn.Parameter(torch.randn(n_nodes, z_dim))
        # 两层GCN层，使用 LeakyReLU 激活
        self.gcn1 = GCNLayer(z_dim, z_dim)
        self.gcn2 = GCNLayer(z_dim, z_dim)
        # 生成均值和对数方差
        self.fc_mu = nn.Linear(z_dim, z_dim)
        self.fc_logvar = nn.Linear(z_dim, z_dim)

    def forward(self, adj):
        """
        adj: 图的邻接矩阵，形状 (n_nodes, n_nodes)
        返回一个 Normal 分布，其均值为所有节点隐变量扁平化后的向量
        """
        norm_adj = adj
        # 利用GCN更新节点特征
        x = self.gcn1(self.node_features, norm_adj)
        x = self.gcn2(x, norm_adj)
        # 计算均值和对数方差
        mu = self.fc_mu(x)       # 形状 (n_nodes, z_dim)
        logvar = self.fc_logvar(x)  # 形状 (n_nodes, z_dim)
        # 扁平化为一个向量
        mu_flat = mu.view(-1)
        logvar_flat = logvar.view(-1)
        return D.Normal(mu_flat, torch.exp(0.5 * logvar_flat))
    

# ----------------------- GraphDecoder (改进版) -----------------------
class GraphDecoder(nn.Module):
    def __init__(self, z_dim, n_nodes):
        super(GraphDecoder, self).__init__()
        self.n_nodes = n_nodes
        self.z_dim = z_dim
        self.fc1 = nn.Linear(n_nodes, n_nodes)
        self.fc2 = nn.Linear(n_nodes, n_nodes)
        self.fc3 = nn.Linear(n_nodes, n_nodes)
        self.fc_mu = nn.Linear(n_nodes, n_nodes)
        self.tanh = nn.Tanh()

    def forward(self, latent_flat):
        """
        latent_flat: 扁平化后的节点隐变量向量，形状 (n_nodes * z_dim,)
        返回一个 Normal 分布，其均值为重构的邻接矩阵（通过非线性层和内积计算）
        """
        # 将扁平向量恢复为 (n_nodes, z_dim)
        node_latent = latent_flat.view(self.n_nodes, self.z_dim)

        # 内积生成初步重构邻接矩阵
        recon = torch.matmul(node_latent, node_latent.T)  # (n_nodes, n_nodes)

        # 三层非线性变换
        h = self.tanh(self.fc1(recon))
        h = self.tanh(self.fc2(h))
        h = self.tanh(self.fc3(h))

        # 输出均值与方差
        mu = self.fc_mu(h)
        sigma = torch.ones_like(mu)
        return D.Normal(mu, sigma)




# ----------------------- DataEncoder -----------------------
# （旧版DataEncoder已被下文"DataEncoder改进"替代，删除冗余定义）


# ----------------------- DataDecoder Definitions -----------------------
    
class ExpressionDecoder(nn.Module):
    def __init__(self, z_dim, n_genes):
        super(ExpressionDecoder, self).__init__()
        # 例如：RNA 解码器多一层 FC
        self.fc1 = nn.Linear(n_genes, n_genes)
        self.fc2 = nn.Linear(n_genes, n_genes)
        self.fc3 = nn.Linear(n_genes, n_genes)
        self.fc_mu = nn.Linear(n_genes, n_genes)
        self.tanh = nn.Tanh()
    def forward(self, u, v):
        recon = u @ v.T                          # (B, n_genes)
        h = self.tanh(self.fc1(recon))
        h = self.tanh(self.fc2(h))
        h = self.tanh(self.fc3(h))
        mu = self.fc_mu(h)
        sigma = torch.ones_like(mu)
        return D.Normal(mu, sigma)

class AtacDecoder(nn.Module):
    """专门给 ATAC 用的解码器"""
    def __init__(self, z_dim, n_peaks):
        super(AtacDecoder, self).__init__()
        # 例如：ATAC 解码器只有两层 FC
        self.fc1 = nn.Linear(n_peaks, n_peaks)
        self.fc2 = nn.Linear(n_peaks, n_peaks)
        self.fc_mu = nn.Linear(n_peaks, n_peaks)
        self.relu = nn.ReLU()
    def forward(self, u, v):
        recon = u @ v.T                          # (B, n_peaks)
        h = self.relu(self.fc1(recon))
        h = self.relu(self.fc2(h))
        mu = self.fc_mu(h)
        sigma = torch.ones_like(mu)
        return D.Normal(mu, sigma)


class Discriminator(nn.Module):
    def __init__(self, z_dim):
        super(Discriminator, self).__init__()
        # 定义隐藏层尺寸，例如扩大2倍，再逐步降维
        hidden_dim1 = z_dim * 2
        hidden_dim2 = z_dim
        hidden_dim3 = z_dim // 2
        
        self.fc1 = nn.Linear(z_dim, hidden_dim1)
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.fc3 = nn.Linear(hidden_dim2, hidden_dim3)
        self.fc4 = nn.Linear(hidden_dim3, 1)  # 输出单一 logit
        
        # 使用 LeakyReLU 激活函数，使梯度在负区间也能流动
        self.leaky_relu = nn.LeakyReLU(0.2)
        # 添加 Dropout 层防止过拟合
        self.dropout = nn.Dropout(0.3)

    def forward(self, u):
        x = self.leaky_relu(self.fc1(u))
        x = self.dropout(x)
        x = self.leaky_relu(self.fc2(x))
        x = self.dropout(x)
        x = self.leaky_relu(self.fc3(x))
        x = self.dropout(x)
        logits = self.fc4(x).squeeze(1)
        return logits

class Prior(nn.Module):
    """先验分布：标准正态分布"""
    def __init__(self, z_dim):
        super(Prior, self).__init__()
        self.z_dim = z_dim

    def forward(self):
        return D.Normal(torch.zeros(self.z_dim).cuda(), torch.ones(self.z_dim).cuda())


# ----------------------- SharedEncoder -----------------------
class SharedEncoder(nn.Module):
    def __init__(self, hidden_dim, z_dim):
        super(SharedEncoder, self).__init__()
        # 从隐藏层到潜在空间的共享网络
        self.fc_res = nn.Linear(hidden_dim, hidden_dim)  # 残差分支
        self.fc2 = nn.Linear(hidden_dim, z_dim)
        self.fc_mu = nn.Linear(z_dim, z_dim)
        self.fc_logvar = nn.Linear(z_dim, z_dim)
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(0.2)

    def forward(self, h):
        # 残差连接
        h_res = self.leaky_relu(self.fc_res(h))
        h = h + h_res
        h = self.dropout(h)
        h2 = self.leaky_relu(self.fc2(h))
        h2 = self.dropout(h2)
        mu = self.fc_mu(h2)
        logvar = self.fc_logvar(h2)
        return D.Normal(mu, torch.exp(0.5 * logvar))

# ----------------------- DataEncoder改进 -----------------------
class DataEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, shared_encoder):
        super(DataEncoder, self).__init__()
        # 模态特异的输入层
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        # 共享的编码器
        self.shared_encoder = shared_encoder
        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        # 输入层映射到共享隐藏维度
        h = self.leaky_relu(self.input_layer(x))
        h = self.dropout(h)
        # 通过共享编码器生成潜在分布
        return self.shared_encoder(h)

# ------------------------ GLUE Network Definition -------------------------
class GLUE(nn.Module):
    def __init__(self, adj_A_init, n_genes, n_peaks, z_dim, hidden_dim=128):
        super(GLUE, self).__init__()
        self.n_genes = n_genes
        self.n_peaks = n_peaks
        self.n_nodes = adj_A_init.shape[0]
        self.z_dim = z_dim
        self.hidden_dim = hidden_dim

        # 共享的编码器模块
        self.shared_encoder = SharedEncoder(hidden_dim, z_dim)

        # 数据编码器：为 RNA 和 ATAC 定义专属输入层，共享后续编码器
        self.x2u = nn.ModuleDict({
            "expression": DataEncoder(n_genes, hidden_dim, self.shared_encoder),
            "atac": DataEncoder(n_peaks, hidden_dim, self.shared_encoder)
        })

        # 将初始邻接矩阵转为可训练参数
        self.register_buffer("adj_A", torch.from_numpy(adj_A_init).float())
        # 图编码器和解码器
        self.g2v = GraphEncoder(self.n_nodes, z_dim)
        self.v2g = GraphDecoder(z_dim, self.n_nodes)
        
        # 数据解码器
        self.u2x = nn.ModuleDict({
            "expression": ExpressionDecoder(z_dim, n_genes),
            "atac": AtacDecoder(z_dim, n_peaks)
        })

        self.idx = {
            "expression": torch.arange(n_genes).cuda(),
            "atac": torch.arange(n_genes, n_genes + n_peaks).cuda()
        }
        self.du = Discriminator(z_dim)
        self.prior_data = Prior(z_dim)
        self.prior_graph = Prior(self.n_nodes * z_dim)
        self.keys = list(self.x2u.keys())

    def encode_data(self, modality, data):
        if modality not in self.x2u:
            raise ValueError(f"Modality {modality} not found.")
        with torch.no_grad():
            data = torch.from_numpy(data).float().to(self.device())
            dist = self.x2u[modality](data)
            return dist.mean.cpu().numpy()

    def encode_graph(self):
        with torch.no_grad():
            v_dist = self.g2v(self.adj_A)
            v_mean = v_dist.mean
            v_mean = v_mean.view(self.n_nodes, self.z_dim)
            return v_mean.cpu().numpy()
        

    def get_shared_embeddings(self, modality, data):
        """
        获取共享权重编码器后的嵌入表示
        modality: "expression" 或 "atac"
        data: 输入数据 (numpy array)
        """
        if modality not in self.x2u:
            raise ValueError(f"Modality {modality} not found.")
        with torch.no_grad():
            # 将数据转换为 Tensor 并移到 GPU
            data = torch.from_numpy(data).float().to(self.device())
            # 通过模态特异输入层
            h = self.x2u[modality].input_layer(data)
            h = self.x2u[modality].leaky_relu(h)
            h = self.x2u[modality].dropout(h)
            # 通过共享编码器获取潜在分布均值
            dist = self.shared_encoder(h)
            return dist.mean.cpu().numpy()

    def device(self):
        return self.adj_A.device

# 以下部分（如 GLUETrainer、其他类）保持不变

class GLUETrainer:
    """GLUE训练器"""
    def __init__(self, net, lam_data=1.0, lam_kl=1.0, lam_graph=1.0, lam_align=1.0, lam_sparse=1.0,
                 modality_weight={"expression": 1.0, "atac": 1.0}, lr=0.0001):
        self.net = net.cuda()
        self.lam_data = lam_data
        self.lam_kl = lam_kl
        self.lam_graph = lam_graph
        self.lam_align = lam_align
        self.lam_sparse = lam_sparse
        self.modality_weight = modality_weight

        # 优化器分别更新图编码器、数据编码器、解码器
        self.vae_optim = optim.Adam(
            itertools.chain(net.g2v.parameters(), net.v2g.parameters(),
                            net.x2u.parameters(), net.u2x.parameters()), lr=lr)
        self.disc_optim = optim.Adam(net.du.parameters(), lr=lr)

        self.scheduler = optim.lr_scheduler.StepLR(self.vae_optim, step_size=20, gamma=0.5)

    def compute_losses(self, data_expression, data_atac, epoch, dsc_only=False):
        net = self.net
        # 构造数据字典
        x = {"expression": data_expression, "atac": data_atac}
        # 构造模态标记：expression 为 0，atac 为 1
        modality_flags = {
            "expression": torch.zeros(data_expression.size(0), dtype=torch.int64).cuda(),
            "atac": torch.ones(data_atac.size(0), dtype=torch.int64).cuda()
        }
        
        # 数据编码：先通过模态特异输入层，再通过共享编码器
        h = {mod: net.x2u[mod].input_layer(x[mod]) for mod in net.keys}
        h = {mod: net.x2u[mod].leaky_relu(h[mod]) for mod in net.keys}
        h = {mod: net.x2u[mod].dropout(h[mod]) for mod in net.keys}
        q_z_x = {mod: net.shared_encoder(h[mod]) for mod in net.keys}
        
        # 重参数采样
        z_sample = {mod: q_z_x[mod].rsample() for mod in net.keys}
        prior_data = net.prior_data()   # p(z)
        prior_graph = net.prior_graph() # p(v)
        
        # 判别器损失（对齐不同模态的潜变量）
        concat_means = torch.cat([q_z_x[mod].mean for mod in net.keys])
        concat_flags = torch.cat([modality_flags[mod] for mod in net.keys])
        dsc_loss = F.binary_cross_entropy_with_logits(net.du(concat_means), concat_flags.float())
        if dsc_only:
            return {"dsc_loss": self.lam_align * dsc_loss}
        
        # ---- 图编码及图解码部分 ----
        q_v = net.g2v(net.adj_A)
        v_sample = q_v.rsample()
        p_G_v = net.v2g(v_sample)
        G_recon_mean = p_G_v.mean
        edge_mask = net.adj_A != 0
        G_target = net.adj_A[edge_mask]
        G_pred = G_recon_mean[edge_mask]
        g_nll = F.mse_loss(G_pred, G_target)
        g_kl = D.kl_divergence(q_v, prior_graph).mean()
        g_elbo = (g_nll + self.lam_kl * g_kl)

        # ---- 拆分图潜变量为 RNA 和 ATAC 部分 ----
        num_rna_nodes = net.n_genes
        num_atac_nodes = net.n_peaks
        v_rna = v_sample[:num_rna_nodes * net.z_dim].view(num_rna_nodes, net.z_dim)
        v_atac = v_sample[num_rna_nodes * net.z_dim:].view(num_atac_nodes, net.z_dim)
        
        # ---- 数据重构损失 ----
        data_recon_loss = {}
        for mod in net.keys:
            if mod == "expression":
                v_mod = v_rna
            elif mod == "atac":
                v_mod = v_atac
            else:
                raise ValueError(f"Unsupported modality: {mod}")
            p_x_z = net.u2x[mod](z_sample[mod], v_mod)
            data_recon_loss[mod] = F.mse_loss(p_x_z.mean, x[mod])
        
        # ---- KL 损失（数据部分） ----
        data_kl_loss = {}
        data_total_loss = {}
        for mod in net.keys:
            kl_val = D.kl_divergence(q_z_x[mod], prior_data).mean()
            data_kl_loss[mod] = kl_val
            data_total_loss[mod] = data_recon_loss[mod] + self.lam_kl * kl_val
        
        # 总数据部分的 ELBO 损失
        total_data_loss = sum(self.modality_weight[mod] * data_total_loss[mod] for mod in net.keys)
        sparsity_loss = torch.mean(torch.abs(G_recon_mean))
        # 总 VAE 损失：数据部分加上图部分，再加上邻接矩阵稀疏正则
        vae_loss = (self.lam_data * total_data_loss + self.lam_graph * g_elbo + self.lam_sparse * sparsity_loss)
        # 生成器损失：包含对抗损失
        generator_loss = vae_loss - self.lam_align * dsc_loss
        
        return {
            "dsc_loss": dsc_loss,
            "vae_loss": vae_loss,
            "gen_loss": generator_loss,
            "g_nll": g_nll,
            "g_kl": g_kl,
            "g_elbo": g_elbo,
            "x_rna_nll": data_recon_loss["expression"],
            "x_rna_kl": data_kl_loss["expression"],
            "x_rna_elbo": data_total_loss["expression"],
            "x_atac_nll": data_recon_loss["atac"],
            "x_atac_kl": data_kl_loss["atac"],
            "x_atac_elbo": data_total_loss["atac"],
            "sparsity_loss": torch.mean(torch.abs(G_recon_mean))
        }

    def train_step(self, batch, epoch):
        data_expression, data_atac = batch
        data_expression = data_expression.cuda()
        data_atac = data_atac.cuda()
        # 判别器优化
        disc_losses = self.compute_losses(data_expression, data_atac, epoch, dsc_only=True)
        self.net.zero_grad()
        disc_losses["dsc_loss"].backward()
        self.disc_optim.step()
        # 生成器 (VAE) 优化
        gen_losses = self.compute_losses(data_expression, data_atac, epoch)
        self.net.zero_grad()
        gen_losses["gen_loss"].backward()
        self.vae_optim.step()
        return gen_losses



    def fit(self, train_loaders, val_loaders=None, n_epochs=10, log_path="loss_log.txt"):
        self.net.train()
        best_state = None
        best_val = float("inf")
        best_epoch = n_epochs
        with open(log_path, "a") as log_file:
            for epoch in range(n_epochs):
                train_losses = []
                for data_expression, data_atac in iterate_unpaired_batches(train_loaders):
                    data_expression = data_expression.to(self.net.device())
                    data_atac = data_atac.to(self.net.device())
                    losses = self.train_step((data_expression, data_atac), epoch)
                    train_losses.append(losses)
                avg_train = {
                    key: np.mean([
                        loss[key].item()
                        if isinstance(loss[key], torch.Tensor)
                        else loss[key]
                        for loss in train_losses
                    ])
                    for key in train_losses[0]
                }
                self.scheduler.step()
                avg_val = None
                if val_loaders is not None:
                    self.net.eval()
                    val_losses = []
                    with torch.no_grad():
                        for data_expression, data_atac in \
                                iterate_unpaired_batches(val_loaders):
                            data_expression = data_expression.to(self.net.device())
                            data_atac = data_atac.to(self.net.device())
                            loss_val = self.compute_losses(data_expression, data_atac, epoch)
                            val_losses.append(loss_val)
                    if len(val_losses) > 0:
                        avg_val = {
                            key: np.mean([
                                loss[key].item()
                                if isinstance(loss[key], torch.Tensor)
                                else loss[key]
                                for loss in val_losses
                            ])
                            for key in val_losses[0]
                        }
                        if avg_val["gen_loss"] < best_val:
                            best_val = avg_val["gen_loss"]
                            best_epoch = epoch + 1
                            best_state = {
                                k: v.detach().cpu().clone()
                                for k, v in self.net.state_dict().items()
                            }
                    self.net.train()
                log_str = (
                    f"Epoch {epoch}: "
                    f"Train -> "
                    f"g_mse: {avg_train['g_nll']:.4f}, "
                    f"g_kl: {avg_train['g_kl']:.4f}, "
                    f"RNA_mse: {avg_train['x_rna_nll']:.4f}, "
                    f"RNA_kl: {avg_train['x_rna_kl']:.4f}, "
                    f"ATAC_mse: {avg_train['x_atac_nll']:.4f}, "
                    f"ATAC_kl: {avg_train['x_atac_kl']:.4f}, "
                    f"dsc: {avg_train['dsc_loss']:.4f}, "
                    f"vae: {avg_train['vae_loss']:.4f}, "
                    f"gen: {avg_train['gen_loss']:.4f}, "
                    f"sparsity: {avg_train['sparsity_loss']:.4f}"
                )
                if avg_val is not None:
                    log_str += (
                        " || Val -> "
                        f"g_mse: {avg_val['g_nll']:.4f}, "
                        f"RNA_mse: {avg_val['x_rna_nll']:.4f}, "
                        f"ATAC_mse: {avg_val['x_atac_nll']:.4f}, "
                        f"gen: {avg_val['gen_loss']:.4f}"
                    )
                print(log_str)
                log_file.write(log_str + "\n")
                log_file.flush()
        if best_state is not None:
            self.net.load_state_dict(best_state)
            # 保存最后的邻接矩阵
            prior_graph = (self.net.adj_A.cpu().detach().numpy() != 0).astype(int)
            np.save("guidance_prior_matrix.npy", prior_graph)
        return best_epoch


# ----------------------- 读取数据和构建邻接矩阵 -----------------------
from sklearn.model_selection import KFold
from scipy.sparse import issparse
# 构建 DataLoader
def make_modality_loader(array, batch_size=32, shuffle=True):
    tensor = torch.tensor(array, dtype=torch.float32)
    dataset = TensorDataset(tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
def make_vae_loaders(rna_array, atac_array, batch_size=32, shuffle=True):
    return {"expression": make_modality_loader(rna_array, batch_size=batch_size, shuffle=shuffle), "atac": make_modality_loader(atac_array, batch_size=batch_size, shuffle=shuffle)}

def iterate_unpaired_batches(loaders):
    rna_loader = loaders["expression"]
    atac_loader = loaders["atac"]
    n_steps = max(len(rna_loader), len(atac_loader))
    rna_iter = iter(rna_loader)
    atac_iter = iter(atac_loader)
    for _ in range(n_steps):
        try:
            (rna_batch,) = next(rna_iter)
        except StopIteration:
            rna_iter = iter(rna_loader)
            (rna_batch,) = next(rna_iter)
        try:
            (atac_batch,) = next(atac_iter)
        except StopIteration:
            atac_iter = iter(atac_loader)
            (atac_batch,) = next(atac_iter)
        yield rna_batch, atac_batch

def evaluate_reconstruction(net, loaders):
    net.eval()
    total_rna_se = 0.0
    total_atac_se = 0.0
    n_rna = 0
    n_atac = 0
    # 测试折内联累计 sum/sumsq，用于 R^2 = 1 - SS_res/SS_tot（与 sklearn r2_score 同约定：
    # SS_tot 以该折自身均值为基准）
    rna_sum = rna_sumsq = 0.0
    atac_sum = atac_sumsq = 0.0
    with torch.no_grad():
        v_dist = net.g2v(net.adj_A)
        v_mean = v_dist.mean.view(net.n_nodes, net.z_dim)
        v_rna = v_mean[:net.n_genes, :]
        v_atac = v_mean[net.n_genes:, :]
        # RNA independently
        for (data_expression,) in loaders["expression"]:
            data_expression = data_expression.to(net.device())
            z_rna = net.x2u["expression"](data_expression).mean
            rna_recon = net.u2x["expression"](z_rna, v_rna).mean
            total_rna_se += torch.sum((rna_recon - data_expression) ** 2, dtype=torch.float64).item()
            rna_sum += torch.sum(data_expression, dtype=torch.float64).item()
            rna_sumsq += torch.sum(data_expression ** 2, dtype=torch.float64).item()
            n_rna += data_expression.numel()
        # ATAC independently
        for (data_atac,) in loaders["atac"]:
            data_atac = data_atac.to(net.device())
            z_atac = net.x2u["atac"](data_atac).mean
            atac_recon = net.u2x["atac"](z_atac, v_atac).mean
            total_atac_se += torch.sum((atac_recon - data_atac) ** 2, dtype=torch.float64).item()
            atac_sum += torch.sum(data_atac, dtype=torch.float64).item()
            atac_sumsq += torch.sum(data_atac ** 2, dtype=torch.float64).item()
            n_atac += data_atac.numel()
    rna_mse = total_rna_se / n_rna
    atac_mse = total_atac_se / n_atac
    rna_sstot = rna_sumsq - rna_sum ** 2 / n_rna
    atac_sstot = atac_sumsq - atac_sum ** 2 / n_atac
    rna_r2 = 1.0 - total_rna_se / rna_sstot if rna_sstot > 0 else float("nan")
    atac_r2 = 1.0 - total_atac_se / atac_sstot if atac_sstot > 0 else float("nan")
    return {"rna_mse": rna_mse, "atac_mse": atac_mse, "multimodal_mse": (rna_mse + atac_mse) / 2.0,
            "rna_r2": rna_r2, "atac_r2": atac_r2,
            "multimodal_r2": (rna_r2 + atac_r2) / 2.0}

#读取数据
rna = ad.read_h5ad("rna-pp.h5ad")
atac = ad.read_h5ad("atac-pp.h5ad")
gene_names = list(rna.var[rna.var["highly_variable"]].index)
peak_names = list(atac.var[atac.var["highly_variable"]].index)
guidance_hvf = nx.read_graphml("guidance-hvf.graphml.gz")
ordered_nodes = (gene_names + peak_names)

adj_matrix_sparse = nx.to_scipy_sparse_array(guidance_hvf, nodelist=ordered_nodes)
adj_matrix = adj_matrix_sparse.toarray()
def normalize_adj_gcn(adj: np.ndarray) -> np.ndarray:
    A = adj + np.eye(adj.shape[0], dtype=adj.dtype)
    deg = np.sum(A, axis=1)
    deg_inv_sqrt = np.power(deg, -0.5)
    deg_inv_sqrt[np.isinf(deg_inv_sqrt)] = 0.0
    D_inv_sqrt = np.diag(deg_inv_sqrt)
    A_hat = D_inv_sqrt @ A @ D_inv_sqrt
    return A_hat
A_norm = normalize_adj_gcn(adj_matrix)
adj_A_init = A_norm
print("Adjacency matrix shape:", adj_A_init)
# ----------------------- 筛选高变异基因和峰值 -----------------------
rna_hv = rna[:, rna.var["highly_variable"]]
atac_hv = atac[:, atac.var["highly_variable"]]

if issparse(rna_hv.X):
    rna_data = rna_hv.X.toarray()
else:
    rna_data = rna_hv.X
if issparse(atac_hv.X):
    atac_data = atac_hv.X.toarray()
else:
    atac_data = atac_hv.X
# ----------------------- 转换为 PyTorch 张量 -----------------------
rna_tensor = torch.tensor(rna_data, dtype=torch.float32)
atac_tensor = torch.tensor(atac_data, dtype=torch.float32)
# 定义基因和峰数
n_genes = rna_tensor.shape[1]
n_peaks = atac_tensor.shape[1]
num_rna = rna_tensor.shape[0]
num_atac = atac_tensor.shape[0]
print("RNA shape:", rna_data.shape)
print("ATAC shape:", atac_data.shape)
# ----------------------- 下采样 -----------------------
rna_numpy = np.asarray(rna_data, dtype=np.float32)
atac_numpy = np.asarray(atac_data, dtype=np.float32)
print("RNA shape:", rna_numpy.shape)
print("ATAC shape:", atac_numpy.shape)
# ----------------------- 数据标准化 -----------------------
# （每折内仅用训练样本拟合scaler；全量标准化在CV之后统一做）

#Five-fold nested cross-validation（外层折评估重构MSE，内层折选择训练轮数）
rna_kfold = KFold(n_splits=5, shuffle=True)
atac_kfold = KFold(n_splits=5, shuffle=True)
rna_splits = list(rna_kfold.split(rna_numpy))
atac_splits = list(atac_kfold.split(atac_numpy))
cv_results = []
outer_final_epochs = []
for fold, (rna_split, atac_split) in enumerate(zip(rna_splits, atac_splits), start=1):
    print("\n======================================")
    print(f"Fold {fold}/5")
    print("======================================")
    rna_train_index, rna_test_index = rna_split
    atac_train_index, atac_test_index = atac_split
    # independent split
    rna_train_raw = rna_numpy[rna_train_index]
    rna_test_raw = rna_numpy[rna_test_index]
    atac_train_raw = atac_numpy[atac_train_index]
    atac_test_raw = atac_numpy[atac_test_index]
    print("RNA train/test:", len(rna_train_index), len(rna_test_index))
    print("ATAC train/test:", len(atac_train_index), len(atac_test_index))
    # scaler only fitted on training samples
    rna_scaler = StandardScaler()
    atac_scaler = StandardScaler()
    rna_train = rna_scaler.fit_transform(rna_train_raw)
    rna_test = rna_scaler.transform(rna_test_raw)
    atac_train = atac_scaler.fit_transform(atac_train_raw)
    atac_test = atac_scaler.transform(atac_test_raw)
    # unpaired loaders
    train_loaders = make_vae_loaders(rna_train, atac_train, batch_size=32, shuffle=True)
    test_loaders = make_vae_loaders(rna_test, atac_test, batch_size=32, shuffle=False)
    # 检查第一个training batch
    for _mod in ("expression", "atac"):
        (_first_batch,) = next(iter(train_loaders[_mod]))
        print(f"{_mod} data contains NaN:", torch.isnan(_first_batch).any())
        print(f"{_mod} data contains Inf:", torch.isinf(_first_batch).any())
    # 内层5折CV：只在外层训练样本上做，用验证集gen_loss选择最佳训练轮数
    inner_best_epochs = []
    rna_inner_splits = list(KFold(n_splits=5, shuffle=True).split(rna_train))
    atac_inner_splits = list(KFold(n_splits=5, shuffle=True).split(atac_train))
    for inner_fold, (rna_inner_split, atac_inner_split) in enumerate(
            zip(rna_inner_splits, atac_inner_splits), start=1):
        print(f"----- Fold {fold} | Inner Fold {inner_fold}/5 -----")
        rna_inner_train_index, rna_inner_val_index = rna_inner_split
        atac_inner_train_index, atac_inner_val_index = atac_inner_split
        # scaler only fitted on inner training samples
        rna_inner_scaler = StandardScaler()
        atac_inner_scaler = StandardScaler()
        rna_inner_train = rna_inner_scaler.fit_transform(rna_train_raw[rna_inner_train_index])
        rna_inner_val = rna_inner_scaler.transform(rna_train_raw[rna_inner_val_index])
        atac_inner_train = atac_inner_scaler.fit_transform(atac_train_raw[atac_inner_train_index])
        atac_inner_val = atac_inner_scaler.transform(atac_train_raw[atac_inner_val_index])
        inner_train_loaders = make_vae_loaders(rna_inner_train, atac_inner_train, batch_size=32, shuffle=True)
        inner_val_loaders = make_vae_loaders(rna_inner_val, atac_inner_val, batch_size=32, shuffle=False)
        net_inner = GLUE(adj_A_init, n_genes, n_peaks, z_dim=250)
        trainer_inner = GLUETrainer(net_inner)
        inner_best_epochs.append(trainer_inner.fit(
            inner_train_loaders, val_loaders=inner_val_loaders, n_epochs=10))
        del trainer_inner
        del net_inner
        torch.cuda.empty_cache()
    final_epochs = int(np.round(np.median(inner_best_epochs)))
    final_epochs = max(1, final_epochs)
    print(f"Fold {fold}: inner best epochs = {inner_best_epochs}")
    print(f"Fold {fold}: final training epochs = {final_epochs}")
    # 用选定的轮数在完整外层训练集上重新训练（无早停），在外层测试折上评估
    net_cv = GLUE(adj_A_init, n_genes, n_peaks, z_dim=250)
    trainer_cv = GLUETrainer(net_cv)
    trainer_cv.fit(train_loaders, val_loaders=None, n_epochs=final_epochs)
    fold_mse = evaluate_reconstruction(net_cv, test_loaders)
    fold_mse["fold"] = fold
    fold_mse["final_epochs"] = final_epochs
    cv_results.append(fold_mse)
    print("RNA MSE:", fold_mse["rna_mse"])
    print("ATAC MSE:", fold_mse["atac_mse"])
    print("Multimodal MSE:", fold_mse["multimodal_mse"])
    print("RNA R2:", fold_mse["rna_r2"])
    print("ATAC R2:", fold_mse["atac_r2"])
    print("Multimodal R2:", fold_mse["multimodal_r2"])
    outer_final_epochs.append(final_epochs)
    del trainer_cv
    del net_cv
    torch.cuda.empty_cache()

rna_mse_values = np.array([result["rna_mse"] for result in cv_results])
atac_mse_values = np.array([result["atac_mse"] for result in cv_results])
multimodal_mse_values = np.array([result["multimodal_mse"] for result in cv_results])
rna_r2_values = np.array([result["rna_r2"] for result in cv_results])
atac_r2_values = np.array([result["atac_r2"] for result in cv_results])
multimodal_r2_values = np.array([result["multimodal_r2"] for result in cv_results])
print("\n======================================")
print("Five-fold CV Reconstruction Results")
print("======================================")
print("RNA reconstruction MSE:")
print("Mean =", rna_mse_values.mean())
print("Std =", rna_mse_values.std())
print("\nATAC reconstruction MSE:")
print("Mean =", atac_mse_values.mean())
print("Std =", atac_mse_values.std())
print("\nMultimodal reconstruction MSE:")
print("Mean =", multimodal_mse_values.mean())
print("Std =", multimodal_mse_values.std())
print("\nRNA reconstruction R2:")
print("Mean =", rna_r2_values.mean())
print("Std =", rna_r2_values.std())
print("\nATAC reconstruction R2:")
print("Mean =", atac_r2_values.mean())
print("Std =", atac_r2_values.std())
print("\nMultimodal reconstruction R2 (equally weighted, paper Supp Fig S1 criterion):")
print("Mean =", multimodal_r2_values.mean())
print("Std =", multimodal_r2_values.std())

# ----------------------- 数据标准化（全量样本，供最终模型与嵌入输出使用） -----------------------
rna_scaler = StandardScaler()
rna_data_std = rna_scaler.fit_transform(rna_numpy)
atac_scaler = StandardScaler()
atac_data_std = atac_scaler.fit_transform(atac_numpy)

final_loaders = make_vae_loaders(rna_data_std, atac_data_std, batch_size=32, shuffle=True)

# ----------------------- 初始化 GLUE 模型和 Trainer -----------------------
net = GLUE(adj_A_init, n_genes, n_peaks, z_dim=250)
trainer = GLUETrainer(net)

# 最终全量训练轮数 = 各外层折选定轮数的中位数
final_epochs = int(np.round(np.median(outer_final_epochs)))
final_epochs = max(1, final_epochs)
print("Final training epochs (median over outer folds):", final_epochs)
trainer.fit(final_loaders, val_loaders=None, n_epochs=final_epochs)
# sample embeddings
rna_embs = net.get_shared_embeddings("expression", rna_data_std)  # 注意：如果你希望的是扩展后的数据，可以使用扩展后的数据
atac_embs = net.get_shared_embeddings("atac", atac_data_std)
rna.obsm["X_glue"] = rna_embs
atac.obsm["X_glue"] = atac_embs

# （BH校正与cis-scaffold推断已由src/regulatory_inference.py负责，此处删除冗余副本）

feature_embs = net.encode_graph()
v_rna = feature_embs[:net.n_genes, :]
v_atac = feature_embs[net.n_genes:, :]

v_rna_full = np.zeros((rna.n_vars, net.z_dim))
hv_gene_indices = [rna.var_names.get_loc(gene) for gene in gene_names]
for i, idx in enumerate(hv_gene_indices):
    v_rna_full[idx, :] = v_rna[i, :]
rna.varm["X_glue"] = v_rna_full
print(rna.varm["X_glue"].shape)

v_atac_full = np.zeros((atac.n_vars, net.z_dim))
hv_peak_indices = [atac.var_names.get_loc(peak) for peak in peak_names]
for i, idx in enumerate(hv_peak_indices):
    v_atac_full[idx, :] = v_atac[i, :]
atac.varm["X_glue"] = v_atac_full
print(atac.varm["X_glue"].shape)

# 保存带 X_glue 嵌入的对象（regulatory_inference.py 的输入）
rna.write("rna-emb.h5ad", compression="gzip")
atac.write("atac-emb.h5ad", compression="gzip")
print("Saved rna-emb.h5ad / atac-emb.h5ad")




