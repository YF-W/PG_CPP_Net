import logging
import os

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from tqdm import tqdm

from utils import MetricsTop, dict_to_str

logger = logging.getLogger('MSA')


class BaseModel():
    def __init__(self, args):
        self.args = args
        self.criterion = nn.L1Loss() if args.train_mode == 'regression' else nn.CrossEntropyLoss()
        self.metrics = MetricsTop(args.train_mode).getMetics(args.dataset_name)

    # =========================================================
    # 训练
    # =========================================================
    def do_train(self, model, dataloader, return_epoch_results=False):
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.1, patience=5
        )

        best_epoch = 0
        if return_epoch_results:
            epoch_results = {'train': [], 'valid': [], 'test': []}

        min_or_max = 'min' if self.args.KeyEval in ['Loss'] else 'max'
        best_valid = 1e8 if min_or_max == 'min' else 0

        global_step = 0

        for epoch in range(1, self.args.epochs + 1):
            # =========================
            # Train
            # =========================
            model.train()
            y_pred, y_true = [], []
            train_loss = 0.0

            # 可选：记录训练阶段loss细分
            task_losses, mmi_losses = [], []
            intra_losses, inter_losses, decommon_losses = [], [], []

            with tqdm(dataloader['train']) as td:
                for batch_data in td:
                    global_step += 1

                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    text = batch_data['text'].to(self.args.device)

                    if self.args.train_mode == 'classification':
                        labels = batch_data['labels']['M'].to(self.args.device).view(-1).long()
                    else:
                        labels = batch_data['labels']['M'].to(self.args.device).float().view(-1, 1)

                    optimizer.zero_grad()

                    outputs = model(
                        text,
                        audio,
                        vision,
                        labels
                    )
                    pred = outputs['result']

                    if 'loss' in outputs:
                        loss = outputs['loss']
                    else:
                        loss = self.criterion(pred, labels)

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=1.0
                     )
                    optimizer.step()

                    train_loss += loss.item()
                    y_pred.append(pred.detach().cpu())
                    y_true.append(labels.detach().cpu())

                    # 记录分项loss（如果模型返回了）
                    if 'task_loss' in outputs:
                        task_losses.append(outputs['task_loss'].item())
                    if 'mmi_loss' in outputs:
                        mmi_losses.append(outputs['mmi_loss'].item())
                    if 'intra_mmi_loss' in outputs:
                        intra_losses.append(outputs['intra_mmi_loss'].item())
                    if 'inter_mmi_loss' in outputs:
                        inter_losses.append(outputs['inter_mmi_loss'].item())
                    if 'decommon_mmi_loss' in outputs:
                        decommon_losses.append(outputs['decommon_mmi_loss'].item())

            train_loss = train_loss / len(dataloader['train'])

            # =========================
            # 原型更新
            # =========================
            with torch.no_grad():
                if hasattr(model, "Model") and hasattr(model.Model, "personality_module"):
                    pm = model.Model.personality_module
                    if hasattr(pm, "_cls_buffer") and len(pm._cls_buffer) > 0:
                        cls_batch = torch.cat(pm._cls_buffer, dim=0)
                        if cls_batch.std() > 1e-3 and torch.isfinite(cls_batch).all():
                            if global_step % 500 == 0:
                                pm.clustering.update(cls_batch)
                        pm._cls_buffer = []

            pred, true = torch.cat(y_pred), torch.cat(y_true)
            train_results = self.metrics(pred, true)

            # 额外loss日志
            extra_loss_log = ""
            if len(task_losses) > 0:
                extra_loss_log += f" task_loss:{np.mean(task_losses):.4f}"
            if len(mmi_losses) > 0:
                extra_loss_log += f" mmi_loss:{np.mean(mmi_losses):.4f}"
            if len(intra_losses) > 0:
                extra_loss_log += f" intra:{np.mean(intra_losses):.4f}"
            if len(inter_losses) > 0:
                extra_loss_log += f" inter:{np.mean(inter_losses):.4f}"
            if len(decommon_losses) > 0:
                extra_loss_log += f" decommon:{np.mean(decommon_losses):.4f}"

            logger.info(
                f">> Epoch:{epoch} : "
                f"TRAIN-({self.args.model_name}) [{epoch - best_epoch}/{epoch}/{self.args.cur_seed}] "
                f">> loss: {round(train_loss, 8)} {dict_to_str(train_results)}{extra_loss_log}"
            )

            # =========================
            # Validation（这里只验证，不画图）
            # =========================
            val_results = self.do_test(
              model,
              dataloader['valid'],
              mode="VAL",
              return_sample_results=False
          )
            cur_valid = val_results[self.args.KeyEval]
            scheduler.step(cur_valid)

            # 每10轮存一次
            if epoch % 10 == 0:
                save_path = (
                    self.args.model_save_dir / str(self.args.dataset_name) /
                    f"{self.args.model_name}_{self.args.dataset_name}_{epoch}.pth"
                )
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save(model.state_dict(), save_path)

            # =========================
            # 保存最佳模型
            # =========================
            isBetter = cur_valid <= (best_valid - 1e-6) if min_or_max == 'min' else cur_valid >= (best_valid + 1e-6)
            if isBetter:
                best_valid, best_epoch = cur_valid, epoch
                torch.save(model.cpu().state_dict(), self.args.model_save_path)
                model.to(self.args.device)

            # =========================
            # 记录epoch结果
            # =========================
            if return_epoch_results:
                train_results["Loss"] = train_loss
                epoch_results['train'].append(train_results)
                epoch_results['valid'].append(val_results)

        # =====================================================
        # 训练结束：加载最佳模型，在测试集上评估并画图
        # =====================================================
        logger.info(f"Load best model from: {self.args.model_save_path}")
        state_dict = torch.load(self.args.model_save_path, map_location=self.args.device)
        model.load_state_dict(state_dict)
        model.to(self.args.device)

        test_results = self.do_test(
          model,
          dataloader['test'],
          mode="TEST",
          return_sample_results=False
      )

        if return_epoch_results:
            epoch_results['test'].append(test_results)
            return epoch_results
        return None

    # =========================================================
    # 测试 / 验证
    # =========================================================
    def do_test(self,model,dataloader,mode="VAL",return_sample_results=False):
        model.eval()
        y_pred, y_true = [], []
        eval_loss = 0.0

        if return_sample_results:
            ids, sample_results = [], []
            all_labels = []
            features = {
                "Feature_t": [],
                "Feature_a": [],
                "Feature_v": [],
                "Feature_f": [],
            }

        # 收集最终融合权重
        all_fused_weights = []

        with torch.no_grad():
            with tqdm(dataloader) as td:
                for batch_data in td:
                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    text = batch_data['text'].to(self.args.device)

                    if self.args.train_mode == 'classification':
                        labels = batch_data['labels']['M'].to(self.args.device).view(-1).long()
                    else:
                        labels = batch_data['labels']['M'].to(self.args.device).float().view(-1, 1)

                    outputs = model(text, audio, vision)
                    pred = outputs['result']

                    # 收集 final_weights
                    if 'fused_weights' in outputs and outputs['fused_weights'] is not None:
                        fw = outputs['fused_weights'].detach().cpu().numpy()
                        all_fused_weights.append(fw)

                    if return_sample_results:
                        ids.extend(batch_data['id'])
                        all_labels.extend(labels.cpu().detach().tolist())
                        preds = outputs["result"].cpu().detach().numpy()
                        sample_results.extend(preds.squeeze())

                    loss = self.criterion(pred, labels)
                    eval_loss += loss.item()
                    y_pred.append(pred.cpu())
                    y_true.append(labels.cpu())

        eval_loss = eval_loss / len(dataloader)
        pred, true = torch.cat(y_pred), torch.cat(y_true)
        eval_results = self.metrics(pred, true)
        eval_results["Loss"] = round(eval_loss, 4)

        # =====================================================
        # 平均权重统计
        # =====================================================
        if len(all_fused_weights) > 0:
            fused_weights = np.concatenate(all_fused_weights, axis=0)  # [N, 4]
            mean_weights = fused_weights.mean(axis=0)
            eval_results["MeanEnhWeight"] = round(float(mean_weights[0]), 4)
            eval_results["MeanDiffWeight"] = round(float(mean_weights[1]), 4)
            eval_results["MeanModWeight"] = round(float(mean_weights[2]), 4)
            eval_results["MeanFusedWeight"] = round(float(mean_weights[3]), 4)

        logger.info(f"{mode}-({self.args.model_name}) >> {dict_to_str(eval_results)}")



        if return_sample_results:
            eval_results["Ids"] = ids
            eval_results["SResults"] = sample_results
            eval_results['Features'] = features
            eval_results['Labels'] = all_labels

        return eval_results