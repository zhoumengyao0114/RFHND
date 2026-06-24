import torch
import numpy as np

class Logger(object):
    
    def __init__(self, runs, info=None) -> None:
        self.infor = info
        self.runs = runs
        self.results = [[] for _ in range(runs)]
    def add_result(self, run, result):
        self.results[run].append(result)
    def print_statistics(self, run=None):
        if run is not None:
            result = 100 * torch.tensor(self.results[run])
            max_test = result[:, 5].max().item()  # 最大值
            all_argmax = torch.where(result[:, 5] == max_test)[0]  # 所有最大值位置
            argmax1 = all_argmax[-1].item()

            max_val = result[:, 4].max().item()
            all_val_argmax = torch.where(result[:, 4] == max_val)[0]  # 所有最大值位置
            argmax2 = all_val_argmax[-1].item()
            print('ACCURACY')
            print(f'Highest Train: {result[:, 3].max():.2f}')
            print(f'Highest Valid: {result[:, 4].max():.2f}')
            print(f'Highest Test: {result[:, 5].max():.2f}')
            print(f'Chosen epoch: {argmax2}')
            print(f'Final Train: {result[argmax2, 3]:.2f}')
            print(f'Final Test: {result[argmax2, 5]:.2f}')
            self.test_acc=result[argmax2, 2]
          

            
        else:
            best_results = []
            best_vals = []
            for run in range(self.runs):
             
                result = 100 * torch.tensor(self.results[run])

                max_test = result[:, 5].max().item()  # 最大值
                all_argmax = torch.where(result[:, 5] == max_test)[0]  # 所有最大值位置
                argmax1 = all_argmax[-1].item()

                max_val = result[:, 4].max().item()
                all_val_argmax = torch.where(result[:, 4] == max_val)[0]  # 所有最大值位置
                argmax2 = all_val_argmax[-1].item()
                best_result = result[argmax2, 5].item()
                best_val = result[argmax2, 4].item()
                best_results.append(best_result)
                best_vals.append(best_val)
            final_result = np.mean(best_results, axis=0)
            final_result_std = np.std(best_results, axis=0)

            final_result_val = np.mean(best_vals, axis=0)
            final_result_std_val = np.std(best_vals, axis=0)
            print('----------------END RESULT------------------')
            print(best_results)
            print(f'END Final Test: {final_result:.2f}')
            print(f'END Final Test std: {final_result_std:.2f}')
            print(best_vals)
            print(f'END Final val: {final_result_val:.2f}')
            print(f'END Final val std: {final_result_std_val:.2f}')
            self.test_acc=final_result
        return [self.test_acc]


