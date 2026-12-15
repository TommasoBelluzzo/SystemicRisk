function tests = test_validators()

    tests = functiontests(localfunctions);

end

function setupOnce(test_case)

    test_directory = fileparts(mfilename('fullpath'));
    project_root = fileparts(test_directory);
    test_case.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(project_root,'Functions','Validation')));

end

function test_canonicalization_idempotence(test_case)

    value = validate_text('example','value');

    verifyClass(test_case,value,'string');
    verifyEqual(test_case,value,"example");
    verifyEqual(test_case,validate_text(value,'value'),value);

    value = validate_enum('serial','value',["serial","parallel"]);

    verifyClass(test_case,value,'string');
    verifyEqual(test_case,validate_enum(value,'value',["serial","parallel"]),value);

    value = validate_number(22,'value',0,100,true,true,true);

    verifyClass(test_case,value,'double');
    verifyEqual(test_case,validate_number(value,'value',0,100,true,true,true),value);

    value = validate_discrete(1,'value',[1 2]);

    verifyClass(test_case,value,'double');
    verifyEqual(test_case,validate_discrete(value,'value',[1 2]),value);

    value = validate_boolean(true,'value');

    verifyClass(test_case,value,'logical');
    verifyEqual(test_case,validate_boolean(value,'value'),value);

end

function test_must_be_path_text(test_case)

    must_be_path_text("example");

    invalid = {'example',""," example",string(missing),["a","b"],1};

    for i = 1:numel(invalid)
        verifyError(test_case,@()must_be_path_text(invalid{i}),"SystemicRisk:InvalidPath");
    end

end

function test_validate_boolean(test_case)

    verifyTrue(test_case,validate_boolean(true,'x'));
    verifyFalse(test_case,validate_boolean(false,'x'));

    invalid_values = { ...
        0, 1, ...
        "false", 'false', "true", 'true', ...
        false(0,0), true(0,0), ...
        [], {}, [true false], {true false} ...
    };

    for i = 1:numel(invalid_values)
        verifyError(test_case,@()validate_boolean(invalid_values{i},'x'),"SystemicRisk:InvalidValue");
    end

end

function test_validate_datetime_array(test_case)

    value = [datetime(2024,1,1); datetime(2024,1,2)];

    actual = validate_datetime_array(value,'value',[2 1],false);

    verifyClass(test_case,actual,'datetime');
    verifySize(test_case,actual,[2 1]);
    verifyEqual(test_case,actual,value);
    verifyEqual(test_case,validate_datetime_array(actual,'value',[2 1],false),value);
    verifyEqual(test_case,validate_datetime_array(flipud(value),'value',[2 1],false),flipud(value));

    with_missing = [value(1);NaT];

    verifyTrue(test_case,isequaln(validate_datetime_array(with_missing,'value',[2 1],true),with_missing));
    verifyTrue(test_case,all(isnat(validate_datetime_array(NaT(2,1),'value',[2 1],true))));

    verifyError(test_case,@()validate_datetime_array(with_missing,'value',[2 1],false),"SystemicRisk:InvalidValue");

    verifyError(test_case,@()validate_datetime_array(value.','value',[2 1],false),"SystemicRisk:InvalidValue");
    verifyError(test_case,@()validate_datetime_array(value+hours(1),'value',[2 1],false),"SystemicRisk:InvalidValue");

    zoned = value;
    zoned.TimeZone = 'UTC';

    verifyError(test_case,@()validate_datetime_array(zoned,'value',[2 1],false),"SystemicRisk:InvalidValue");
    verifyError(test_case,@()validate_datetime_array(["2024-01-01";"2024-01-02"],'value',[2 1],false),"SystemicRisk:InvalidValue");
    verifyError(test_case,@()validate_datetime_array(NaT(0,1),'value',[0 1],true),"SystemicRisk:InvalidValue");

end

function test_validate_discrete(test_case)

    allowed_values = [0.00, 0.01, 0.05, 0.10];

    verifyEqual(test_case,validate_discrete(0.05,'x',allowed_values),0.05);
    verifyEqual(test_case,validate_discrete(0,'x',allowed_values),0.00);
    verifyError(test_case,@()validate_discrete(0.03,'x',allowed_values),"SystemicRisk:InvalidValue");
    verifyError(test_case,@()validate_discrete(0.05 + 1e-10,'x',allowed_values),"SystemicRisk:InvalidValue");
    verifyError(test_case,@()validate_discrete(1,'x',allowed_values),"SystemicRisk:InvalidValue");

end

function test_validate_enum(test_case)

    verifyEqual(test_case,validate_enum('parallel','value',["serial","parallel"]),"parallel");
    verifyEqual(test_case,validate_enum("serial",'value',["serial","parallel"]),"serial");
    verifyError(test_case,@()validate_enum("Parallel",'value',["serial","parallel"]),"SystemicRisk:InvalidValue");
    verifyError(test_case,@()validate_enum("other",'value',["serial","parallel"]),"SystemicRisk:InvalidValue");
    verifyError(test_case,@()validate_enum(1,'value',"1"),"SystemicRisk:InvalidValue");

end

function test_validate_fields(test_case)

    value = struct('First',1,'Second',2);
    validate_fields(value,{'Second','First'},'value');

    verifyError(test_case,@()validate_fields(value,{'First','Third'},'value'),"SystemicRisk:MissingField");
    verifyError(test_case,@()validate_fields(value,{'First'},'value'),"SystemicRisk:UnknownField");
    verifyError(test_case,@()validate_fields(value,{'first','Second'},'value'),"SystemicRisk:MissingField");
    verifyError(test_case,@()validate_fields([value value],{'First','Second'},'value'),"SystemicRisk:InvalidValue");
    verifyError(test_case,@()validate_fields(1,{'First'},'value'),"SystemicRisk:InvalidValue");

end

function test_validate_fields_optional(test_case)

    required = {'First'};
    optional = {'Second'};
    validate_fields(struct('First',1),required,'value',optional);
    validate_fields(struct('First',1,'Second',2),required,'value',optional);

    verifyError(test_case,@()validate_fields(struct('Second',2),required,'value',optional),"SystemicRisk:MissingField");
    verifyError(test_case,@()validate_fields(struct('First',1,'second',2),required,'value',optional),"SystemicRisk:UnknownField");
    verifyError(test_case,@()validate_fields(struct('First',1,'Third',3),required,'value',optional),"SystemicRisk:UnknownField");

end

function test_validate_identifier_array_case_insensitive_uniqueness(test_case)

    verifyError(test_case,@()validate_identifier_array(["A","a"],'value',[1 2]),"SystemicRisk:InvalidValue");
    verifyError(test_case,@()validate_identifier_array(["BRK.B";"brk.b"],'value',[2 1]),"SystemicRisk:InvalidValue");
    verifyError(test_case,@()validate_identifier_array(["A","A"],'value',[1 2]),"SystemicRisk:InvalidValue");

    values = ["A_B","A-B","A.B"];

    verifyEqual(test_case,validate_identifier_array(values,'value',[1 3]),values);

end

function test_validate_identifier_array_invalid_values(test_case)

    values = ["",string(missing),"12345678901234567","_A","-A",".A","A B"," A","A ","A/B","A:B","A+B","A@B","Aé", ...
        "A__B","A..B","A--B","A_-B","A_.B","A-_B","A-.B","A._B","A.-B","_______","A__", ...
        string(['A' char(9) 'B']),string(['A' newline 'B']),string(['A' char(0) 'B'])];

    for i = 1:numel(values)
        verifyError(test_case,@()validate_identifier_array(values(i),'value',[1 1]),"SystemicRisk:InvalidValue");
    end

    verifyError(test_case,@()validate_identifier_array('A','value',[1 1]),"SystemicRisk:InvalidValue");
    verifyError(test_case,@()validate_identifier_array({'A'},'value',[1 1]),"SystemicRisk:InvalidValue");
    verifyError(test_case,@()validate_identifier_array(["A","B"],'value',[2 1]),"SystemicRisk:InvalidValue");

end

function test_validate_identifier_array_valid_values(test_case)

    values = ["A","0","BRK.B","a_b-C.9","1234567890123456","A_"];

    verifyEqual(test_case,validate_identifier_array(values,'value',[1 6]),values);
    verifyEqual(test_case,validate_identifier_array(values.','value',[6 1]),values.');
    verifyEqual(test_case,validate_identifier_array("Ab-1",'value',[1 1]),"Ab-1");
    verifyEqual(test_case,validate_identifier_array(values,'value',[1 6]),validate_identifier_array(validate_identifier_array(values,'value',[1 6]),'value',[1 6]));

end

function test_validate_number_bounds(test_case)

    verifyEqual(test_case,validate_number(0,'value',0,1,true,true,false),0);
    verifyEqual(test_case,validate_number(1,'value',0,1,true,true,false),1);
    verifyEqual(test_case,validate_number(0.5,'value',0,1,false,false,false),0.5);
    verifyError(test_case,@()validate_number(0,'value',0,1,false,true,false),"SystemicRisk:InvalidValue");
    verifyError(test_case,@()validate_number(1,'value',0,1,true,false,false),"SystemicRisk:InvalidValue");
    verifyError(test_case,@()validate_number(-1,'value',0,1,true,true,false),"SystemicRisk:InvalidValue");
    verifyError(test_case,@()validate_number(2,'value',0,1,true,true,false),"SystemicRisk:InvalidValue");
    verifyEqual(test_case,validate_number(500,'value',500,Inf,true,false,true),500);
    verifyError(test_case,@()validate_number(500.5,'value',500,Inf,true,false,true),"SystemicRisk:InvalidValue");

end

function test_validate_number_type(test_case)

    verifyEqual(test_case,validate_number(0.5,'value',0,1,true,true,false),0.5);

    invalid = {true,"1",single(1),int32(1),sparse(1),[0 1],[],NaN,Inf,-Inf,1i};

    for i = 1:numel(invalid)
        verifyError(test_case,@()validate_number(invalid{i},'value',0,1,true,true,false),"SystemicRisk:InvalidValue");
    end

end

function test_validate_numeric_array(test_case)

    value = [0 1; NaN 2];

    actual = validate_numeric_array(value,'value',[2 2],0,2,true,true,true,true);

    verifyClass(test_case,actual,'double');
    verifySize(test_case,actual,[2 2]);
    verifyTrue(test_case,isequaln(actual,value));
    verifyTrue(test_case,isequaln(validate_numeric_array(actual,'value',[2 2],0,2,true,true,true,true),value));
    verifyTrue(test_case,isequaln(validate_numeric_array(NaN(2,2),'value',[2 2],0,2,true,true,true,true),NaN(2,2)));

    invalid = {single(ones(2)),int32(ones(2)),true(2),sparse(ones(2)),ones(2)+1i,ones(2,2,2),[],ones(1,4),[0 Inf; 1 2],[0 -Inf; 1 2],[-1 1; 1 2],[0 3; 1 2],[0 1.5; 1 2]};

    for i = 1:numel(invalid)
        verifyError(test_case,@()validate_numeric_array(invalid{i},'value',[2 2],0,2,true,true,true,true),"SystemicRisk:InvalidValue");
    end

    verifyError(test_case,@()validate_numeric_array(value,'value',[2 2],0,2,true,true,true,false),"SystemicRisk:InvalidValue");
    verifyError(test_case,@()validate_numeric_array(value,'value',[2 2],0,2,false,true,true,true),"SystemicRisk:InvalidValue");
    verifyError(test_case,@()validate_numeric_array(value,'value',[2 2],0,2,true,false,true,true),"SystemicRisk:InvalidValue");

    verifyEqual(test_case,validate_numeric_array([-1 0.5],'value',[1 2],-Inf,Inf,false,false,false,false),[-1 0.5]);

end

function test_validate_string_array(test_case)

    value = ["Firm A","Firm B"];

    actual = validate_string_array(value,'value',[1 2]);

    verifyClass(test_case,actual,'string');
    verifySize(test_case,actual,[1 2]);
    verifyEqual(test_case,actual,value);
    verifyEqual(test_case,validate_string_array(actual,'value',[1 2]),value);

    verifyEqual(test_case,validate_string_array(["A","A"],'value',[1 2]),["A","A"]);
    verifyEqual(test_case,validate_string_array("USD",'value',[1 1]),"USD");

    invalid = {'AB',{'A','B'},["A";"B"],["A",""],["A",string(missing)],[" A","B"],["A","B "],strings(0,2),1};

    for i = 1:numel(invalid)
        verifyError(test_case,@()validate_string_array(invalid{i},'value',[1 2]),"SystemicRisk:InvalidValue");
    end

end

function test_validate_text(test_case)

    verifyEqual(test_case,validate_text('example','value'),"example");
    verifyEqual(test_case,validate_text("example",'value'),"example");

    invalid_values = { ...
        string(missing), ...
        '', ' ', "", " ", ...
        ' example', 'example ', " example", "example ", ...
        ["a", "b"], ['a'; 'b'], {'a'; 'b'}, ...
        [char(10) char(10)], ['a' char(0)], ...
        0, 1, false, true, ...
    }; %#ok<CHARTEN>

    for i = 1:numel(invalid_values)
        verifyError(test_case,@()validate_text(invalid_values{i},'value'),"SystemicRisk:InvalidValue");
    end

end
