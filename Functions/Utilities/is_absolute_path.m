% Determines whether a path is absolute on the current platform.

function absolute = is_absolute_path(path)

    arguments
        path {must_be_path_text}
    end

    if (ispc())
        absolute = ~isempty(regexp(char(path),'^(?:[A-Za-z]:[\\/]|[\\/]{2})','once'));
    else
        absolute = startsWith(path,"/");
    end

end
