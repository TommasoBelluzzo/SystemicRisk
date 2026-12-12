function setup_execution_case(test_case,raw,dataset)

    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    root = string(fixture.Folder);
    copyfile(test_case.TestData.VersionPath,fullfile(root,'VERSION'));
    test_case.TestData.Root = root;
    test_case.TestData.Dataset = persist_test_dataset(fullfile(root,'source.mat'),dataset);
    test_case.TestData.Configuration = write_configuration(root,raw);

end
