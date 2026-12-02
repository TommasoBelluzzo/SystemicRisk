% Validates a filename component for the current platform.

function value = validate_filename_component(value,path)

    value = validate_text(value,path);
    prefix = char(value);

    if (any(prefix == '/') || any(prefix == char(92)) || any(double(prefix) < 32) || any(value == [".",".."]))
        invalid_value(path,'a valid single filename component is required');
    end

    if (ispc())
        if (any(ismember(prefix,'<>:"|?*')) || endsWith(value,'.') || ~isempty(regexpi(prefix,'^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\.|$)','once')))
            invalid_value(path,'a valid Windows filename component is required');
        end
    end

end
