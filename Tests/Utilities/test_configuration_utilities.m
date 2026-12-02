function tests = test_configuration_utilities()
% TEST_CONFIGURATION_UTILITIES Validate reusable filesystem utilities.

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    test_directory = fileparts(mfilename('fullpath'));
    project_root = fileparts(fileparts(test_directory));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(project_root,'Functions','Utilities')));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(project_root,'Functions','Validation')));

end

function setup(test_case)

    fixture = test_case.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture());
    test_case.TestData.Root = string(fixture.Folder);

end

function test_absolute_path(test_case)

    verifyTrue(test_case,is_absolute_path(test_case.TestData.Root));
    verifyFalse(test_case,is_absolute_path("relative/example.txt"));

    if (ispc())
        verifyTrue(test_case,is_absolute_path("C:\example"));
        verifyTrue(test_case,is_absolute_path("\\server\share"));
        verifyFalse(test_case,is_absolute_path("C:example"));
        verifyFalse(test_case,is_absolute_path("\example"));
    else
        verifyTrue(test_case,is_absolute_path("/example"));
        verifyFalse(test_case,is_absolute_path("C:\example"));
    end

end

function test_resolve_path(test_case)

    root = test_case.TestData.Root;
    absolute_path = fullfile(root,"example.txt");
    verifyEqual(test_case,resolve_path("example.txt",root),absolute_path);
    verifyEqual(test_case,resolve_path(absolute_path,root),absolute_path);
    verifyError(test_case,@()resolve_path("example.txt","relative"),'SystemicRisk:InvalidPath');

    if (ispc())
        verifyError(test_case,@()resolve_path("C:example.txt",root),'SystemicRisk:InvalidPath');
        verifyError(test_case,@()resolve_path("\example.txt",root),'SystemicRisk:InvalidPath');
    end

end

function test_read_utf8_file(test_case)

    path = fullfile(test_case.TestData.Root,"example.txt");
    text = ['Example ' char(233)];
    bytes = unicode2native(text,'UTF-8');
    write_bytes(path,bytes);
    verifyEqual(test_case,read_utf8_file(path),text);
    write_bytes(path,[uint8([239 187 191]) bytes]);
    verifyEqual(test_case,read_utf8_file(path),text);
    write_bytes(path,uint8([]));
    verifyEmpty(test_case,read_utf8_file(path));

end

function test_invalid_utf8_file(test_case)

    path = fullfile(test_case.TestData.Root,"invalid.txt");
    verifyError(test_case,@()read_utf8_file(path),'SystemicRisk:FileReadFailed');
    write_bytes(path,uint8([255 254]));
    verifyError(test_case,@()read_utf8_file(path),'SystemicRisk:InvalidUTF8');

end

function write_bytes(path,bytes)

    file_id = fopen(path,'wb');
    assert(file_id ~= -1);
    cleanup = onCleanup(@()fclose(file_id));
    fwrite(file_id,bytes,'uint8');
    clear cleanup;

end
