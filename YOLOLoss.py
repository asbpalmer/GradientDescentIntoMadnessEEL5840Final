import keras

class YOLOLoss(keras.Loss):
    def __init__(self, num_classes, lambda_coord, lambda_noobj, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj
        
        
    def call(self, y_true, y_pred):
        # extract relevant multipliers based on presence of objects
        labels_true = y_true[:, :, :, :self.num_classes]
        has_obj = keras.ops.any(labels_true, axis=-1, keepdims=True)
        noobjs_true = keras.ops.logical_not(has_obj)
        
        # extract true values for the bounding boxes
        x_hat = keras.ops.expand_dims(y_true[:, :, :, self.num_classes+1], axis=-1)
        y_hat = keras.ops.expand_dims(y_true[:, :, :, self.num_classes+2], axis=-1)
        w_hat = keras.ops.expand_dims(y_true[:, :, :, self.num_classes+3], axis=-1)
        w_root_hat = keras.ops.sqrt(w_hat)
        h_hat = keras.ops.expand_dims(y_true[:, :, :, self.num_classes+4], axis=-1)
        h_root_hat = keras.ops.sqrt(h_hat)
        
        # extract info on predictions
        labels_pred = y_pred[:, :, :, :self.num_classes]
        c = keras.ops.expand_dims(y_pred[:, :, :, self.num_classes], axis=-1)
        
        # extract predicted bounding boxes
        x = keras.ops.expand_dims(y_pred[:, :, :, self.num_classes+1], axis=-1)
        y = keras.ops.expand_dims(y_pred[:, :, :, self.num_classes+2], axis=-1)
        w = keras.ops.expand_dims(y_pred[:, :, :, self.num_classes+3], axis=-1)
        w_root = keras.ops.sqrt(w)
        h = keras.ops.expand_dims(y_pred[:, :, :, self.num_classes+4], axis=-1)
        h_root = keras.ops.sqrt(h)
        
        # COORD ERRORS
        # determine the error of the bounding box's coordinates
        x2_error = keras.ops.square(x - x_hat)
        y2_error = keras.ops.square(y - y_hat)
        xy_error = keras.ops.add(x2_error, y2_error)
        
        # determine the error of the bounding box's size
        w_sqrt_error = keras.ops.square(w_root - w_root_hat)
        h_sqrt_error = keras.ops.square(h_root - h_root_hat)
        wh_error = keras.ops.add(w_sqrt_error, h_sqrt_error)
        
        # accumulate bbox errors
        coord_errors = keras.ops.sum(keras.ops.multiply(self.lambda_coord, keras.ops.multiply(has_obj, keras.ops.add(xy_error, wh_error))), axis=-1)
        
        # CONFIDENCE ERROR
        # determine IoU_pred^truth to determine what confidence should be
        # determine the true bbox data
        true_horz_disp = keras.ops.divide(w_hat, 2)
        true_vert_disp = keras.ops.divide(h_hat, 2)
        left_edge_true = x_hat - true_horz_disp
        top_edge_true = y_hat - true_vert_disp
        right_edge_true = x_hat + true_horz_disp
        bottom_edge_true = y_hat + true_vert_disp
        true_area = keras.ops.multiply(w_hat, h_hat)
        
        # determine the predicted bbox data
        pred_horz_disp = keras.ops.divide(w, 2)
        pred_vert_disp = keras.ops.divide(h, 2)
        left_edge_pred = x - pred_horz_disp
        top_edge_pred = y - pred_vert_disp
        right_edge_pred = x + pred_horz_disp
        bottom_edge_pred = y + pred_vert_disp
        pred_area = keras.ops.multiply(w, h)
        
        # determine overlaps in either dimension
        hor_overlap = keras.ops.maximum(0, keras.ops.minimum(right_edge_pred, right_edge_true) - keras.ops.maximum(left_edge_pred, left_edge_true))
        ver_overlap = keras.ops.maximum(0, keras.ops.minimum(bottom_edge_pred, bottom_edge_true) - keras.ops.maximum(top_edge_pred, top_edge_true))
        intersect = keras.ops.multiply(hor_overlap, ver_overlap)
        
        # overlap = A_true + A_pred - double_counted_intersect
        union = true_area + pred_area - intersect
        
        # confidence should be the IoU of the region with the true bbox
        c_hat = keras.ops.divide_no_nan(intersect, union)
        
        # determine confidence errors, which only count when there is an object
        conf_diffs = keras.ops.square(c - c_hat)
        has_obj_errors = keras.ops.multiply(has_obj, conf_diffs)
        no_obj_errors = keras.ops.multiply(self.lambda_noobj, keras.ops.multiply(noobjs_true, conf_diffs))
        conf_errors = keras.ops.sum(keras.ops.add(has_obj_errors, no_obj_errors), axis=-1)
        
        # CLASSIFICATION ERROR
        grid_class_errors = keras.ops.square(labels_true - labels_pred)
        class_errors = keras.ops.sum(keras.ops.multiply(has_obj, grid_class_errors), axis=-1)
        
        total_loss = keras.ops.add(coord_errors, keras.ops.add(conf_errors, class_errors))
        
        # sum for every cell in the grid
        return keras.ops.sum(keras.ops.sum(total_loss, axis=-1), axis=-1)