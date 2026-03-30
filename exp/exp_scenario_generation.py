from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")


class Exp_Scenario_Generation(Exp_Basic):
    def __init__(self, args):
        super(Exp_Scenario_Generation, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    @staticmethod
    def _extract_future(batch_y, pred_len):
        return batch_y[:, -pred_len:, :]

    def vali(self, vali_loader):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in vali_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                x_target = self._extract_future(batch_y, self.args.pred_len)
                if isinstance(self.model, nn.DataParallel):
                    loss = self.model.module.diffusion_loss(batch_x, batch_x_mark, x_target, batch_y_mark)
                else:
                    loss = self.model.diffusion_loss(batch_x, batch_x_mark, x_target, batch_y_mark)
                total_loss.append(loss.item())
        self.model.train()
        return float(np.average(total_loss))

    def train(self, setting):
        train_data, train_loader = self._get_data(flag="train")
        vali_data, vali_loader = self._get_data(flag="val")
        test_data, test_loader = self._get_data(flag="test")

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        result_path = os.path.join("./results", setting)
        if not os.path.exists(result_path):
            os.makedirs(result_path)

        time_now = time.time()
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        model_optim = self._select_optimizer()

        history = []
        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []
            self.model.train()
            epoch_time = time.time()

            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                x_target = self._extract_future(batch_y, self.args.pred_len)

                if isinstance(self.model, nn.DataParallel):
                    loss = self.model.module.diffusion_loss(batch_x, batch_x_mark, x_target, batch_y_mark)
                else:
                    loss = self.model.diffusion_loss(batch_x, batch_x_mark, x_target, batch_y_mark)

                loss.backward()
                model_optim.step()
                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print("\tspeed: {:.4f}s/iter; left time: {:.4f}s".format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

            epoch_train_loss = float(np.average(train_loss))
            vali_loss = self.vali(vali_loader)
            test_loss = self.vali(test_loader)

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            print(
                "Epoch: {0}, Steps: {1} | Train Diffusion Loss: {2:.7f} Vali Diffusion Loss: {3:.7f} Test Diffusion Loss: {4:.7f}".format(
                    epoch + 1, train_steps, epoch_train_loss, vali_loss, test_loss
                )
            )

            history.append([epoch + 1, epoch_train_loss, vali_loss, test_loss])
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break
            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = os.path.join(path, "checkpoint.pth")
        self.model.load_state_dict(torch.load(best_model_path))

        history_arr = np.array(history, dtype=np.float32)
        np.save(os.path.join(result_path, "diffusion_loss_history.npy"), history_arr)
        np.savetxt(
            os.path.join(result_path, "diffusion_loss_history.csv"),
            history_arr,
            delimiter=",",
            header="epoch,train_diffusion_loss,val_diffusion_loss,test_diffusion_loss",
            comments="",
        )
        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag="test")
        if test:
            print("loading model")
            self.model.load_state_dict(torch.load(os.path.join("./checkpoints/" + setting, "checkpoint.pth")))

        samples_per_context = max(1, int(getattr(self.args, "scenario_samples_per_context", 1)))
        preds, trues = [], []
        preds_scaled = []
        self.model.eval()
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in test_loader:
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                true = self._extract_future(batch_y, self.args.pred_len)
                generated_list = []
                for _ in range(samples_per_context):
                    if isinstance(self.model, nn.DataParallel):
                        out = self.model.module.sample(batch_x, batch_x_mark, batch_y_mark)
                    else:
                        out = self.model.sample(batch_x, batch_x_mark, batch_y_mark)
                    generated_list.append(out.unsqueeze(1))  # [B, 1, L, C]
                outputs = torch.cat(generated_list, dim=1).detach().cpu().numpy()  # [B, K, L, C]
                true = true.detach().cpu().numpy()

                preds_scaled.append(outputs)
                if test_data.scale:
                    shape_o = outputs.shape  # [B, K, L, C]
                    outputs = test_data.inverse_transform(
                        outputs.reshape(shape_o[0] * shape_o[1] * shape_o[2], -1)
                    ).reshape(shape_o)
                    shape_t = true.shape  # [B, L, C]
                    true = test_data.inverse_transform(
                        true.reshape(shape_t[0] * shape_t[1], -1)
                    ).reshape(shape_t)

                preds.append(outputs)
                trues.append(true)

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        preds_scaled = np.concatenate(preds_scaled, axis=0)
        print("scenario test shape [N, K, L, C] / [N, L, C]:", preds.shape, trues.shape)

        folder_path = "./results/" + setting + "/"
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        # Use first sample per context for scalar metric logging.
        preds_first = preds[:, 0, :, :]
        np.save(folder_path + "scenario_generated.npy", preds)
        np.save(folder_path + "scenario_generated_scaled.npy", preds_scaled)
        np.save(folder_path + "scenario_true.npy", trues)
        np.save(folder_path + "scenario_mae.npy", np.array([np.mean(np.abs(preds_first - trues))], dtype=np.float32))
        np.save(folder_path + "scenario_mse.npy", np.array([np.mean((preds_first - trues) ** 2)], dtype=np.float32))
        if hasattr(test_data, "pred_dates_array"):
            np.save(folder_path + "scenario_pred_dates.npy", test_data.pred_dates_array[: preds.shape[0]])

        with open("result_scenario_generation.txt", "a", encoding="utf-8") as f:
            mse = float(np.mean((preds_first - trues) ** 2))
            mae = float(np.mean(np.abs(preds_first - trues)))
            f.write(setting + "  \n")
            f.write("scenario_mse:{}, scenario_mae:{}".format(mse, mae))
            f.write("\n\n")
        return
