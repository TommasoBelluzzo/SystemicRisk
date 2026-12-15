% Reads a UTF-8 text file, rejecting incomplete reads and invalid encoding.
%
% [NOTES]
% An optional UTF-8 byte order mark is removed.

function source = read_utf8_file(file_path)

    arguments
        file_path {must_be_path_text}
    end

    [file_id,message] = fopen(file_path,'rb');

    if (file_id == -1)
        error('SystemicRisk:FileReadFailed','Cannot open file "%s": %s',file_path,message);
    end

    cleanup = onCleanup(@()fclose(file_id));

    if (fseek(file_id,0,'eof') ~= 0)
        error('SystemicRisk:FileReadFailed','Cannot seek to the end of file "%s".',file_path);
    end

    byte_count = ftell(file_id);

    if (byte_count < 0 || fseek(file_id,0,'bof') ~= 0)
        error('SystemicRisk:FileReadFailed','Cannot determine the size or rewind file "%s".',file_path);
    end

    if (byte_count == 0)
        bytes = uint8([]);
    else
        [bytes,read_count] = fread(file_id,byte_count,'*uint8');
        bytes = bytes.';

        if (read_count ~= byte_count)
            error('SystemicRisk:FileReadFailed','Cannot read file "%s": expected %d bytes, read %d.',file_path,byte_count,read_count);
        end
    end

    clear cleanup;

    % Accept an optional UTF-8 byte order mark; reject invalid UTF-8.
    if (numel(bytes) >= 3 && isequal(bytes(1:3),uint8([239 187 191])))
        bytes = bytes(4:end);
    end

    try
        source = native2unicode(bytes,'UTF-8');
        encoded = unicode2native(source,'UTF-8');
    catch exception
        invalid = MException('SystemicRisk:InvalidUTF8','The file must contain valid UTF-8.');
        throw(addCause(invalid,exception));
    end

    if (~isequal(reshape(encoded,1,[]),reshape(bytes,1,[])))
        error('SystemicRisk:InvalidUTF8','The file must contain valid UTF-8.');
    end

end
