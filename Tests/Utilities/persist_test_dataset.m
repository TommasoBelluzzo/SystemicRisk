function dataset = persist_test_dataset(dataset_path,dataset)

    save(dataset_path,'dataset');
    dataset = load_dataset(dataset_path);

end
