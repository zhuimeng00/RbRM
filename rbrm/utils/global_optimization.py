import numpy as np
import open3d as o3d

class GeometricConstraintOptimizer:
    def __init__(self, use_adaptive=True, base_dist_threshold=2.0, scale_ratio=0.01, angle_threshold=5.0):
        """
        :param use_adaptive: 是否启用自适应阈值 (True/False)
        :param base_dist_threshold: 固定距离阈值 (mm)，仅当 use_adaptive=False 或计算失败时使用
        :param scale_ratio: 自适应比例 (默认 1% 的包围盒对角线长度)
        :param angle_threshold: 判定共轴/正交的角度阈值 (度)
        """
        self.use_adaptive = use_adaptive
        self.base_dist_thresh = base_dist_threshold
        self.scale_ratio = scale_ratio
        self.angle_thresh_rad = np.radians(angle_threshold)

        # 运行时动态计算的阈值
        self.current_dist_thresh = base_dist_threshold

    def optimize(self, all_models):
        """
        主入口：直接修改传入的模型列表 (In-place modification)
        """
        print("\n=== 进入全局几何约束优化模块 (Global Optimization) ===")

        # 1. 计算自适应阈值
        if self.use_adaptive:
            self._compute_adaptive_threshold(all_models)
        else:
            self.current_dist_thresh = self.base_dist_thresh
            print(f"  [配置] 使用固定距离阈值: {self.current_dist_thresh:.4f} mm")

        # 2. 提取具备轴线特征的模型
        axis_models = []
        for model in all_models:
            # 确保模型有效且有轴线
            if model.type in ['cylinder', 'prism', 'cone', 'torus'] and \
               model.axis_vector is not None and \
               np.linalg.norm(model.axis_vector) > 1e-6:
                axis_models.append(model)

        if len(axis_models) < 2:
            print("  [提示] 可优化模型不足 2 个，跳过优化。")
            return

        # 3. 聚类：找到哪些模型属于同一个“轴系”
        groups = self._cluster_coaxial_primitives(axis_models)

        # 4. 对每一组进行联合优化
        optimized_count = 0
        for group_idx, model_indices in groups.items():
            group_members = [axis_models[i] for i in model_indices]
            if len(group_members) > 1:
                print(f"  [优化] 发现共轴组 ID {group_idx}: 包含 {len(group_members)} 个几何体 ({[m.type for m in group_members]})")
                self._optimize_single_group(group_members)
                optimized_count += 1
            else:
                # 孤立几何体，不做处理
                pass

        if optimized_count == 0:
            print("  [结果] 未发现需要共轴对齐的几何体组合。")
        else:
            print(f"  [结果] 完成了 {optimized_count} 组几何体的共轴优化。")

    def optimize_opt(self, all_models):
        """
        主入口：依次执行 共轴优化 -> 正交优化
        直接修改传入的模型列表 (In-place modification)
        """
        print("\n=== 进入全局几何约束优化模块 (Global Optimization) ===")

        # 0. 筛选有效模型
        valid_models = [m for m in all_models if self._is_valid_primitive(m)]
        if len(valid_models) < 2:
            print("  [提示] 有效几何体不足 2 个，跳过优化。")
            return

        # 1. 预处理：统一轴向量属性
        self._unify_axis_attributes(valid_models)

        # 2. 计算自适应距离阈值
        if self.use_adaptive:
            self._compute_adaptive_threshold(valid_models)
        else:
            print(f"  [配置] 使用固定距离阈值: {self.base_dist_thresh:.4f} mm")
            self.current_dist_thresh = self.base_dist_thresh

        # 3. 第一阶段：共轴优化 (Coaxial Optimization)
        # 返回的是对象列表的列表: [[model_a, model_b], [model_c], ...]
        coaxial_groups = self._optimize_coaxial(valid_models)

        # 4. 第二阶段：正交优化 (Orthogonal Optimization)
        # 仅当存在多个独立的共轴组时，才需要检查它们之间的垂直关系
        if len(coaxial_groups) > 1:
            self._optimize_orthogonal(coaxial_groups)

        print("=== 全局优化结束 ===\n")

    def _is_valid_primitive(self, model):
        """判断是否为具备轴线的几何体"""
        # 排除 Sphere (无轴) 或其他杂项
        if model.type not in ['cylinder', 'prism', 'cone', 'torus']:
            return False

        # 检查轴向量是否存在且有效
        vec = getattr(model, 'axis_vector', None)
        if vec is None:
            # 尝试兼容其他属性名
            vec = getattr(model, 'direction', None) or getattr(model, 'axis', None)

        if vec is not None and np.linalg.norm(vec) > 1e-6:
            return True
        return False

    def _unify_axis_attributes(self, models):
        """确保每个模型都有标准的 axis_vector 属性"""
        for model in models:
            if not hasattr(model, 'axis_vector') or model.axis_vector is None:
                # 尝试从旧属性迁移
                vec = getattr(model, 'direction', None) or getattr(model, 'axis', None)
                if vec is not None:
                    model.axis_vector = np.array(vec, dtype=float)
                else:
                    # 兜底：默认 Z 轴 (防止崩溃，但在 _is_valid_primitive 应该已经被过滤)
                    model.axis_vector = np.array([0.0, 0.0, 1.0])
            else:
                model.axis_vector = np.array(model.axis_vector, dtype=float)

    def _optimize_coaxial(self, models):
        """执行共轴聚类与参数统一"""
        # 1. 聚类 (返回字典 {group_id: [indices]})
        groups_dict = self._cluster_coaxial_indices(models)

        coaxial_groups_objects = []
        optimized_count = 0

        # 2. 遍历每一组进行优化
        for _, indices in groups_dict.items():
            group_members = [models[i] for i in indices]
            coaxial_groups_objects.append(group_members)

            # 只有多于1个成员才需要"对齐"
            if len(group_members) > 1:
                # print(f"  [共轴优化] 组包含 {len(group_members)} 个特征: {[m.type for m in group_members]}")
                self._align_single_group(group_members)
                optimized_count += 1

        if optimized_count > 0:
            print(f"  [结果] 完成了 {optimized_count} 组几何体的共轴对齐。")

        return coaxial_groups_objects

    def _optimize_orthogonal(self, groups):
        """执行组间正交约束"""
        print("  [正交检查] 正在分析轴系间的垂直关系...")

        # 1. 按组内包含的特征数量排序 (大组作为基准)
        # 逻辑：特征越多的轴系越可能是"基体"，信任度越高
        sorted_groups = sorted(groups, key=lambda g: len(g), reverse=True)

        # 锁定最大的组作为主基准 (Primary Datum)
        primary_group = sorted_groups[0]
        primary_axis = self._get_representative_axis(primary_group)

        fixed_axes = [primary_axis] # 已固定的方向池
        count_adjusted = 0

        # 2. 遍历其余较小的组
        for i in range(1, len(sorted_groups)):
            current_group = sorted_groups[i]
            current_axis = self._get_representative_axis(current_group)

            is_modified = False

            # 检查与主基准的关系
            # 这里简化逻辑：只检查与"主基准"的关系。如果需要复杂约束网，可以用图优化
            dot_prod = np.dot(current_axis, primary_axis)

            # 判断是否近似垂直 (Dot 接近 0)
            # 阈值：sin(angle_thresh)
            ortho_limit = np.sin(self.angle_thresh_rad)

            if abs(dot_prod) < ortho_limit:
                # print(f"    -> 发现近似垂直: 组{i} (Dot={dot_prod:.4f})")

                # 强制正交化 (施密特正交化: v_new = v - (v·n)n)
                # 剔除在主轴上的投影分量
                correction = current_axis - dot_prod * primary_axis
                norm = np.linalg.norm(correction)

                if norm > 1e-6:
                    new_axis = correction / norm
                    # 应用修正
                    self._apply_axis_to_group(current_group, new_axis)
                    count_adjusted += 1
                    is_modified = True
                    # print(f"       已修正为精确正交。")

            # (可选) 也可以检查平行，强行对齐。但共轴步骤通常已经处理了平行。

        if count_adjusted > 0:
            print(f"  [结果] 强制修正了 {count_adjusted} 个轴系的正交性。")

    def _cluster_coaxial_indices(self, models):
        """基于距离和角度的聚类算法"""
        n = len(models)
        # 邻接矩阵：1表示相连，0表示不连
        adj_matrix = np.zeros((n, n), dtype=bool)

        for i in range(n):
            adj_matrix[i, i] = True # 自己连自己
            for j in range(i + 1, n):
                v1 = models[i].axis_vector
                v2 = models[j].axis_vector
                v1 = v1 / np.linalg.norm(v1)
                v2 = v2 / np.linalg.norm(v2)

                # 1. 角度检查 (共轴必须平行)
                dot = abs(np.dot(v1, v2))
                if dot > 1.0: dot = 1.0
                angle = np.arccos(dot)

                if angle > self.angle_thresh_rad:
                    continue # 角度偏差过大，不共轴

                # 2. 距离检查 (轴线距离)
                c1 = self._get_center(models[i])
                c2 = self._get_center(models[j])

                # 计算 c1 到 轴2(c2, v2) 的垂直距离
                vec = c1 - c2
                cross_prod = np.cross(vec, v2)
                dist = np.linalg.norm(cross_prod)

                if dist < self.current_dist_thresh:
                    adj_matrix[i, j] = adj_matrix[j, i] = True

        # 提取连通分量 (BFS)
        groups = {}
        visited = set()
        group_id = 0

        for i in range(n):
            if i in visited: continue

            # 开始新的搜索
            stack = [i]
            current_members = []
            while stack:
                curr = stack.pop()
                if curr in visited: continue
                visited.add(curr)
                current_members.append(curr)

                # 找邻居
                neighbors = np.where(adj_matrix[curr])[0]
                for nb in neighbors:
                    if nb not in visited:
                        stack.append(nb)

            groups[group_id] = current_members
            group_id += 1

        return groups

    def _align_single_group(self, group_models):
        """将一组模型强制对齐到统一的最优轴线"""
        # 1. 计算平均轴向 (PCA / 特征向量法)
        M = np.zeros((3, 3))
        for model in group_models:
            v = model.axis_vector
            v = v / np.linalg.norm(v)
            # 权重：棱柱 > 圆柱/圆锥 (因为平面法向通常更准)
            w = 2.0 if model.type == 'prism' else 1.0
            M += w * np.outer(v, v)

        eigvals, eigvecs = np.linalg.eigh(M)
        best_axis = eigvecs[:, np.argmax(eigvals)] # 最大特征值对应的特征向量

        # 2. 计算最佳轴线位置 (加权 2D 中心)
        # 建立局部坐标系 u, v 垂直于 best_axis
        u = np.cross(best_axis, np.array([1, 0, 0]))
        if np.linalg.norm(u) < 1e-3:
            u = np.cross(best_axis, np.array([0, 1, 0]))
        u /= np.linalg.norm(u)
        v = np.cross(best_axis, u)

        # 选取第一个点作为参考原点
        ref_p = self._get_center(group_models[0])

        coords_2d = []
        weights = []
        for model in group_models:
            c = self._get_center(model)
            vec = c - ref_p
            # 投影到 uv 平面
            coords_2d.append([np.dot(vec, u), np.dot(vec, v)])
            w = 2.0 if model.type == 'prism' else 1.0
            weights.append(w)

        mean_uv = np.average(coords_2d, axis=0, weights=weights)
        optimized_origin = ref_p + mean_uv[0]*u + mean_uv[1]*v

        # 3. 应用结果
        self._apply_axis_to_group(group_models, best_axis, fixed_origin=optimized_origin)

    def _apply_axis_to_group(self, group_models, new_axis, fixed_origin=None):
        """将新轴应用到模型组"""
        for model in group_models:
            old_axis = model.axis_vector

            # 1. 修正方向 (保持正反一致性)
            if np.dot(old_axis, new_axis) < 0:
                final_axis = -new_axis
            else:
                final_axis = new_axis

            model.axis_vector = final_axis
            # 同步回原始属性 (为了兼容后续代码)
            if hasattr(model, 'direction'): model.direction = final_axis
            if hasattr(model, 'axis'): model.axis = final_axis

            # 2. 修正位置 (如果指定了轴线原点)
            if fixed_origin is not None:
                old_c = self._get_center(model)
                # 投影到新轴线上
                vec = old_c - fixed_origin
                proj_dist = np.dot(vec, final_axis)
                new_c = fixed_origin + proj_dist * final_axis

                self._update_center(model, new_c)

    def _get_center(self, model):
        """统一获取中心点"""
        if hasattr(model, 'bottom_center') and model.bottom_center is not None:
            return np.array(model.bottom_center)
        if hasattr(model, 'center') and model.center is not None: # Torus
            return np.array(model.center)
        return np.array([0,0,0])

    def _update_center(self, model, new_center):
        """更新模型的所有位置参数"""
        # 计算偏移量
        old_c = self._get_center(model)
        offset = new_center - old_c

        if hasattr(model, 'bottom_center') and model.bottom_center is not None:
            model.bottom_center = np.array(model.bottom_center) + offset

        if hasattr(model, 'top_center') and model.top_center is not None:
            model.top_center = np.array(model.top_center) + offset

        if hasattr(model, 'center') and model.center is not None: # Torus
            model.center = np.array(model.center) + offset

        if hasattr(model, 'point_on_axis') and model.point_on_axis is not None:
            model.point_on_axis = np.array(model.point_on_axis) + offset

        if hasattr(model, 'cone_vertex') and model.cone_vertex is not None:
            model.cone_vertex = np.array(model.cone_vertex) + offset

    def _get_representative_axis(self, group):
        """获取组的代表轴向"""
        if not group: return np.array([0,0,1])
        vec = group[0].axis_vector
        return vec / np.linalg.norm(vec)

    def _compute_adaptive_threshold(self, models):
        """计算自适应阈值"""
        min_b = np.array([np.inf]*3)
        max_b = np.array([-np.inf]*3)
        valid = False

        for m in models:
            # 尝试从点云获取包围盒
            if hasattr(m, 'data') and m.data is not None:
                try:
                    mn = m.data.get_min_bound()
                    mx = m.data.get_max_bound()
                    min_b = np.minimum(min_b, mn)
                    max_b = np.maximum(max_b, mx)
                    valid = True
                except: pass
            # 备选：从中心点估算
            elif hasattr(m, 'bottom_center') and m.bottom_center is not None:
                c = np.array(m.bottom_center)
                min_b = np.minimum(min_b, c)
                max_b = np.maximum(max_b, c)
                valid = True

        if valid and not np.isinf(min_b[0]):
            diag = np.linalg.norm(max_b - min_b)
            # 动态阈值 = 对角线 * 比例
            val = diag * self.scale_ratio
            # 设置下限 0.5mm，防止太小
            self.current_dist_thresh = max(val, 0.1)  # 0.5
            print(f"  [配置] 自适应阈值启用: 全局尺寸={diag:.2f}, 设定阈值={self.current_dist_thresh:.4f} mm (Ratio={self.scale_ratio})")
        else:
            self.current_dist_thresh = self.base_dist_thresh
            print(f"  [警告] 无法计算包围盒，回退至固定阈值: {self.current_dist_thresh:.4f} mm")
