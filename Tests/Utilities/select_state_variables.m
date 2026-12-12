function dataset = select_state_variables(dataset,include,indices)

    if (include)
        dataset.StateVariableNames = dataset.StateVariableNames(indices);
        dataset.StateVariables = dataset.StateVariables(:,indices);
    else
        dataset = rmfield(dataset,{'StateVariableNames','StateVariables'});
    end

end
