function tests = test_identifier_array()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    test_directory = fileparts(mfilename('fullpath'));
    project_root = fileparts(fileparts(test_directory));
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(project_root,'Functions','Validation')));

end

function test_valid_identifiers(test_case)

    values = ["A","0","BRK.B","a_b-C.9","1234567890123456","A_"];
    verifyEqual(test_case,validate_identifier_array(values,'value',[1 6]),values);
    verifyEqual(test_case,validate_identifier_array(values.','value',[6 1]),values.');
    verifyEqual(test_case,validate_identifier_array("Ab-1",'value',[1 1]),"Ab-1");
    verifyEqual(test_case,validate_identifier_array(values,'value',[1 6]),validate_identifier_array(validate_identifier_array(values,'value',[1 6]),'value',[1 6]));

end

function test_invalid_identifiers(test_case)

    values = ["",string(missing),"12345678901234567","_A","-A",".A","A B"," A","A ","A/B","A:B","A+B","A@B","Aé", ...
        "A__B","A..B","A--B","A_-B","A_.B","A-_B","A-.B","A._B","A.-B","_______","A__", ...
        string(['A' char(9) 'B']),string(['A' char(10) 'B']),string(['A' char(0) 'B'])];

    for i = 1:numel(values)
        verifyError(test_case,@()validate_identifier_array(values(i),'value',[1 1]),'SystemicRisk:InvalidValue');
    end

    verifyError(test_case,@()validate_identifier_array('A','value',[1 1]),'SystemicRisk:InvalidValue');
    verifyError(test_case,@()validate_identifier_array({'A'},'value',[1 1]),'SystemicRisk:InvalidValue');
    verifyError(test_case,@()validate_identifier_array(["A","B"],'value',[2 1]),'SystemicRisk:InvalidValue');

end

function test_case_insensitive_uniqueness(test_case)

    verifyError(test_case,@()validate_identifier_array(["A","a"],'value',[1 2]),'SystemicRisk:InvalidValue');
    verifyError(test_case,@()validate_identifier_array(["BRK.B";"brk.b"],'value',[2 1]),'SystemicRisk:InvalidValue');
    verifyError(test_case,@()validate_identifier_array(["A","A"],'value',[1 2]),'SystemicRisk:InvalidValue');
    values = ["A_B","A-B","A.B"];
    verifyEqual(test_case,validate_identifier_array(values,'value',[1 3]),values);

end
