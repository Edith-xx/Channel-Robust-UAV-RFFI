
if __name__ == '__main__':
    conf = Config()
    writer = SummaryWriter("logs")
    device = torch.device("cuda:" + str(conf.device_num))
    RANDOM_SEED = 300
    set_seed(RANDOM_SEED)
    run_for = 'Train'
    if run_for == 'Train':
        X_train, X_val, Y_train, Y_val  = read_train_data()
        train_dataset = TensorDataset(torch.Tensor(X_train), torch.Tensor(Y_train))
        val_dataset = TensorDataset(torch.Tensor(X_val), torch.Tensor(Y_val))
        X_test, Y_test = read_test_data()
        test_dataset = TensorDataset(torch.Tensor(X_test), torch.Tensor(Y_test))
        train_dataloader = DataLoader(train_dataset, batch_size=conf.batch_size, shuffle=True, drop_last=True)#drop_last为True则丢失最后一个不完整的批次
        val_dataloader = DataLoader(val_dataset, batch_size=conf.test_batch_size, shuffle=True, drop_last=False)##数据封装格式修改为和paper6一样，运行速度更快
        test_dataloader = DataLoader(test_dataset)
        extractor = Extractor().to(device)
        print(extractor)
        model = Extractor()
        loss = nn.NLLLoss()
        if torch.cuda.is_available():
            loss = loss.to(device)
        optim_extractor = torch.optim.Adam(extractor.parameters(), lr=conf.lr, weight_decay=0)
        time_start = time.time()
        train_losses, train_accies, val_losses, val_accies = train_and_evaluate(extractor,
                                                                                loss_function=loss,
                                                                                train_dataloader=train_dataloader,
                                                                                val_dataloader=val_dataloader,
                                                                                optimizer1=optim_extractor,
                                                                                epochs=conf.epochs,
                                                                                writer=writer, save_path_extractor=conf.save_path,
                                                                                device_num=conf.device_num,)
        time_end = time.time()
        time_sum = time_end - time_start
        print("total training time is: %s" % time_sum)
        extractor = torch.load('model_weight/extractor.pth')
        pred_devices, real_devices = test(extractor, test_dataloader)

