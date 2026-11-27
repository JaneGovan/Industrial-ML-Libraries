from utils.data_loader import DataPreprocess, fold_out_cross_validation
from models import XGBoostREG


def main():
    print("Hello, welcome to IMLL !")

    # 数据预处理
    train_data = DataPreprocess("data/药水分析train.xlsx", ["Fe3+","Fe2+","Cu2+","HCL 滴定","酸度 实时","比重","ORP","线速","蚀刻时间","温度"], ["正面蚀刻速率","背面蚀刻速率"])
    test_data = DataPreprocess("data/药水分析test.xlsx", ["Fe3+","Fe2+","Cu2+","HCL 滴定","酸度 实时","比重","ORP","线速","蚀刻时间","温度"], ["正面蚀刻速率","背面蚀刻速率"])

    # 模型初始化
    model = XGBoostREG()

    # 模型训练
    model.train(train_data.processed_features_array, train_data.processed_labels_array)

    # 模型推理
    predict_results = model.predict(test_data.processed_features_array)
    gt_results = test_data.processed_labels_array
    print(f"预测值：\n{predict_results[0]}\n真实值：\n{gt_results[0]}")

    # 模型评估
    eval_results = model.evaluate(test_data.processed_features_array, test_data.processed_labels_array, target_distinction=True)
    print(f"模型评估：\n{eval_results}")

    # onnx模型导出
    model.save_model(type='onnx')


if __name__ == "__main__":
    main()
