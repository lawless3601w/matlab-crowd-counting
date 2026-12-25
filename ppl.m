
%% =========================================================================
% MINI-PROJECT: PEOPLE DETECTION AND COUNTING
%
% Approach:
% 1. Image acquisition
% 2. Lighting and contrast normalization
% 3. Frontal face detection
% 4. Upper-body detection
% 5. Face-to-body matching
% 6. Duplicate upper-body suppression
% 7. People counting and visualization
%
%% =========================================================================

clear;
close all;
clc;

%% STEP 1: LOAD IMAGE

[filename, pathname] = uigetfile( ...
    {'*.jpg;*.png;*.jpeg;*.bmp', 'Image Files'}, ...
    'Select an Image');

if isequal(filename, 0)
    disp('No image selected.');
    return;
end

I = imread(fullfile(pathname, filename));

figure('Name', 'Original Image');
imshow(I);
title('Original Image');


%% STEP 2: LIGHTING AND CONTRAST NORMALIZATION

if size(I,3) == 3
    I_gray = rgb2gray(I);
else
    I_gray = I;
end

% Gamma correction
I_gamma = imadjust(I_gray, [], [], 0.65);

% CLAHE enhancement
I_norm = adapthisteq(I_gamma, ...
    'ClipLimit', 0.03, ...
    'NumTiles', [12 12], ...
    'Distribution', 'uniform');

figure('Name', 'Enhanced Image');
imshow(I_norm);
title('Lighting and Contrast Normalization');


%% STEP 3: FRONTAL FACE DETECTION

disp('Initializing frontal face detector...');

faceDetector = vision.CascadeObjectDetector( ...
    'FrontalFaceCART', ...
    'MinSize', [35 35], ...
    'ScaleFactor', 1.08, ...
    'MergeThreshold', 3);

face_boxes = step(faceDetector, I_norm);

fprintf('Frontal faces detected: %d\n', ...
    size(face_boxes,1));


%% STEP 4: UPPER-BODY DETECTION

disp('Initializing upper-body detector...');

bodyDetector = vision.CascadeObjectDetector( ...
    'UpperBody', ...
    'MinSize', [50 50], ...
    'ScaleFactor', 1.1, ...
    'MergeThreshold', 4);

body_boxes = step(bodyDetector, I_norm);

fprintf('Upper bodies detected: %d\n', ...
    size(body_boxes,1));


%% STEP 5: FACE-TO-BODY MATCHING

% Start with face detections
final_bboxes = face_boxes;

% Process each upper-body detection
if ~isempty(body_boxes)

    for i = 1:size(body_boxes,1)

        body = body_boxes(i,:);

        body_x = body(1);
        body_y = body(2);
        body_w = body(3);
        body_h = body(4);

        body_center_x = body_x + body_w/2;

        duplicate = false;

        % Compare body with every detected face
        for j = 1:size(face_boxes,1)

            face = face_boxes(j,:);

            face_center_x = face(1) + face(3)/2;
            face_center_y = face(2) + face(4)/2;

            % Horizontal alignment
            horizontal_match = ...
                abs(face_center_x - body_center_x) < 0.40 * body_w;

            % Face should be in the upper region of the body
            vertical_match = ...
                face_center_y >= body_y - 0.15 * body_h && ...
                face_center_y <= body_y + 0.65 * body_h;

            if horizontal_match && vertical_match

                duplicate = true;
                break;

            end

        end

        % Add body only if no matching face exists
        if ~duplicate

            final_bboxes = [final_bboxes; body];

        end

    end

end


%% STEP 6: DUPLICATE SUPPRESSION

if ~isempty(final_bboxes)

    overlap_matrix = bboxOverlapRatio( ...
        final_bboxes, final_bboxes);

    areas = final_bboxes(:,3) .* final_bboxes(:,4);

    % Process larger detections first
    [~, order] = sort(areas, 'descend');

    keep = true(size(final_bboxes,1),1);

    for a = 1:length(order)

        i = order(a);

        if ~keep(i)
            continue;
        end

        for b = a+1:length(order)

            j = order(b);

            if ~keep(j)
                continue;
            end

            % Calculate horizontal center distance
            center_x_i = final_bboxes(i,1) + ...
                final_bboxes(i,3)/2;

            center_x_j = final_bboxes(j,1) + ...
                final_bboxes(j,3)/2;

            dx = abs(center_x_i - center_x_j);

            avg_w = (final_bboxes(i,3) + ...
                final_bboxes(j,3))/2;

            % Suppress highly overlapping detections
            if overlap_matrix(i,j) > 0.45 && ...
                    dx < 0.25 * avg_w

                keep(j) = false;

            end

        end

    end

    final_bboxes = final_bboxes(keep,:);

end


%% STEP 7: COUNT PEOPLE

peopleCount = size(final_bboxes,1);


%% STEP 8: DISPLAY DETECTION RESULTS

figure('Name', 'People Detection Results');

imshow(I);
hold on;

for i = 1:peopleCount

    rectangle('Position', final_bboxes(i,:), ...
        'EdgeColor', 'g', ...
        'LineWidth', 2);

    text(final_bboxes(i,1), ...
        max(1, final_bboxes(i,2)-15), ...
        sprintf('Person %d', i), ...
        'Color', 'yellow', ...
        'FontSize', 10, ...
        'FontWeight', 'bold');

end

title(sprintf('People Detected: %d', peopleCount));

hold off;


%% STEP 9: DISPLAY FINAL STATISTICS

fprintf('\n');
fprintf('========================================\n');
fprintf('       PEOPLE DETECTION RESULTS\n');
fprintf('========================================\n');

fprintf('Image: %s\n', filename);

fprintf('Frontal Faces: %d\n', ...
    size(face_boxes,1));

fprintf('Upper Bodies: %d\n', ...
    size(body_boxes,1));

fprintf('Final People Count: %d\n', ...
    peopleCount);

fprintf('========================================\n');

disp('Detection process completed successfully.');
