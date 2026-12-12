% [INPUT]
% txt = A string representing the text to clear.
%
% [OUTPUT]
% out = A string representing the escaped text.
%
% [NOTES]
% The function strips HTML tags and escapes backslashes.

function out = clear_text(txt)

    if (isempty(txt))
        out = txt;
    else
        out = regexprep(txt,'<[^>]*>','');
        out = strrep(out,filesep(),[filesep() filesep()]);
    end

end